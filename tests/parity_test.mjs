/**
 * Automated Notebook-to-Browser Parity Test (< 1e-6 tolerance).
 * Run: node tests/parity_test.mjs
 */

import fs from "node:fs";
import path from "node:path";
import { predictModelAFromVector, predictModelBFromFlags } from "../docs/js/inference.js";

const weightsPath = path.resolve("docs/data/model_weights.json");
const vectorsPath = path.resolve("tests/parity_vectors.json");

if (!fs.existsSync(weightsPath) || !fs.existsSync(vectorsPath)) {
  console.error("Missing exported JSON files. Export from Kaggle notebook first.");
  process.exit(1);
}

const weights = JSON.parse(fs.readFileSync(weightsPath, "utf-8"));
const vectors = JSON.parse(fs.readFileSync(vectorsPath, "utf-8"));
const tol = vectors.tolerance ?? 1e-6;

if (weights.checksum_sha256 !== vectors.checksum_sha256) {
  console.error(`Checksum mismatch: weights=${weights.checksum_sha256} vs vectors=${vectors.checksum_sha256}`);
  process.exit(1);
}

let maxErrA = 0;
for (let i = 0; i < vectors.model_a_vectors.length; i++) {
  const { x, expected_prob } = vectors.model_a_vectors[i];
  const { prob } = predictModelAFromVector(x, weights.model_a);
  const err = Math.abs(prob - expected_prob);
  if (err > maxErrA) maxErrA = err;
  if (err > tol) {
    console.error(`Model A parity FAIL at idx ${i}: js=${prob}, py=${expected_prob}, err=${err}`);
    process.exit(1);
  }
}

let maxErrB = 0;
for (let i = 0; i < vectors.model_b_vectors.length; i++) {
  const { flags, expected_score } = vectors.model_b_vectors[i];
  const { score } = predictModelBFromFlags(flags, weights.model_b);
  const err = Math.abs(score - expected_score);
  if (err > maxErrB) maxErrB = err;
  if (err > tol) {
    console.error(`Model B parity FAIL at idx ${i}: js=${score}, py=${expected_score}, err=${err}`);
    process.exit(1);
  }
}

console.log(JSON.stringify({
  status: "PARITY_PASSED",
  checksum_sha256: weights.checksum_sha256,
  tolerance: tol,
  model_a_tested: vectors.model_a_vectors.length,
  model_a_max_abs_err: Number(maxErrA.toExponential(3)),
  model_b_tested: vectors.model_b_vectors.length,
  model_b_max_abs_err: Number(maxErrB.toExponential(3)),
}, null, 2));
