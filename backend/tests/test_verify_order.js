const fs = require('fs');
const src = fs.readFileSync('frontend/app.js', 'utf8');
const start = src.indexOf('  function orderByVerification(');
const end = src.indexOf('  let lastVerifyPlan', start);
const orderByVerification = new Function(src.slice(start, end) + '; return orderByVerification;')();
const v = (match, met, n) => ({ match, requirements: [...Array(n)].map((_, i) => ({ status: i < met ? 'met' : 'unclear' })) });
const rows = [{ id: '09_2651', verify: v('partial', 1, 4) }, { id: '17_1001', verify: v('partial', 3, 4) },
              { id: 'x_no', verify: v('no', 0, 4) }, { id: 'x_unchecked' }, { id: 'x_yes', verify: v('yes', 4, 4) }];
const got = orderByVerification(rows).map(r => r.id).join(',');
if (got !== 'x_yes,17_1001,09_2651,x_unchecked,x_no') throw new Error(got);
console.log('order ok:', got);
