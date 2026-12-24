import asyncio

from app.image_metadata import ImageMetadata
from app.metadata_rerank import rerank


class Store:
    def __init__(self, ids):
        self.meta = {i: ImageMetadata.model_validate({'caption': f'frame {i}', 'people_count_estimate': 1,
                                                       'people': [{'description': f'person {i}'}]}) for i in ids}

    def get(self, image_id):
        return self.meta.get(image_id)


class Client:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.prompts = answer, error, []

    def is_ready(self):
        return True

    async def structured(self, prompt, evidence, deadline, response_schema=None):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.answer


IDS = ['08_1.jpg', '08_2.jpg', '08_3.jpg', '08_4.jpg']


def test_picks_come_first_and_unknown_ids_are_dropped():
    client = Client({'ranked': ['08_3.jpg', 'made_up.jpg', '08_1.jpg']})
    ids, picked = asyncio.run(rerank(client, Store(IDS), 'a person', IDS, keep=2))
    assert picked == ['08_3.jpg', '08_1.jpg']
    assert ids == ['08_3.jpg', '08_1.jpg', '08_2.jpg', '08_4.jpg']
    assert 'person 08_2.jpg' in client.prompts[0]


def test_failure_keeps_the_original_order():
    client = Client(error=RuntimeError('quota'))
    assert asyncio.run(rerank(client, Store(IDS), 'a person', IDS, keep=2)) == (IDS, [])
    assert asyncio.run(rerank(None, Store(IDS), 'a person', IDS, keep=2)) == (IDS, [])
