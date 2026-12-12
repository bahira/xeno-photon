'use strict';
// node code/test_superspear_crosscheck.cjs /path/to/superspear
// Finite-grid comparisons only; does not certify the full domain.
const path = require('node:path');
const root = process.argv[2];
if (!root) throw new Error('Usage: node code/test_superspear_crosscheck.cjs /path/to/superspear');
const {kernels} = require(path.resolve(root, 'packages/spear-kernels/index.cjs'));
const refs = {
  sigmoid: x => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)),
  silu: x => x * (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x))),
};
let bad = false;
for (const [name, ref] of Object.entries(refs)) {
  for (const variant of ['precise', 'fast']) {
    const kernel = kernels[name][variant];
    if (!kernel) continue;
    const mod = new WebAssembly.Module(Buffer.from(kernel.wasmBase64, 'base64'));
    const wasm = new WebAssembly.Instance(mod, {env: {exp: Math.exp}}).exports.spear;
    let parity = 0, error = 0, arg = 0;
    for (let i = 0; i <= 16000; i++) {
      const x = -8 + i * 16 / 16000, a = kernel.eval(x), b = wasm(x), truth = ref(x);
      if (![a, b, truth].every(Number.isFinite)) { bad = true; continue; }
      parity = Math.max(parity, Math.abs(a - b));
      if (Math.abs(a - truth) > error) { error = Math.abs(a - truth); arg = x; }
    }
    console.log(`${name} ${variant}: points=16001 JS-WASM_max_abs=${parity.toExponential(4)} reference_max_abs=${error.toExponential(4)} at x=${arg.toFixed(3)}`);
    if (parity > 1e-12) bad = true;
  }
}
console.log('RESULT:', bad ? 'FAIL' : 'PASS (JS/WASM parity only; approximation error is reported, not asserted)');
process.exitCode = bad ? 1 : 0;
