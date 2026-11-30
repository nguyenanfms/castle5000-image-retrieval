// The search tab's order after Gemini's check: matches first, partial and unchecked in search order, rejected last.
const fs = require('fs');
const src = fs.readFileSync('frontend/app.js', 'utf8');
const start = src.indexOf('  function orderByVerification(');
const orderByVerification = new Function(src.slice(start, src.indexOf('  let lastVerifyPlan', start)) + '; return orderByVerification;')();
const row = (id, match) => ({ id, verify: match ? { match } : undefined });
const got = orderByVerification([row('a', 'no'), row('b'), row('c', 'partial'), row('d', 'no'), row('e', 'yes'), row('f')])
  .map(r => r.id).join('');
if (got !== 'ebcfad') throw new Error(got);
console.log('order ok:', got);
