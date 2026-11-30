// The search tab's order after Gemini's check: matches first, partial/unchecked in search order, rejected last,
// except the search's top 3, which keep their place even when rejected (the description may be loose).
const fs = require('fs');
const src = fs.readFileSync('frontend/app.js', 'utf8');
const pick = (name, next) => src.slice(src.indexOf(`  function ${name}(`), src.indexOf(next, src.indexOf(`  function ${name}(`)));
const code = pick('searchTop', '\n') + '\n' + pick('orderByVerification', '  let lastVerifyPlan');
const orderByVerification = new Function(code + '; return orderByVerification;')();
const row = (id, rank, match) => ({ id, final_rank: rank, verify: match ? { match } : undefined });
const got = orderByVerification([row('a', 1, 'no'), row('b', 2), row('c', 3, 'partial'), row('d', 4, 'no'),
                                 row('e', 30, 'yes'), row('f', 5)]).map(r => r.id).join('');
if (got !== 'eabcfd') throw new Error(got);
console.log('order ok:', got);
