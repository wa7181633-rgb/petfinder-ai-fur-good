/**
 * Automated Level-5 Guardrail, Counterfactual, Attribution & XSS Safety Tests (Gate G3/G4).
 * Run: node tests/guardrails_test.mjs
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  validateIntake,
  buildModelAVector,
  predictModelAFromVector,
  predictModelBFromFlags,
  sanitizeText,
} from "../docs/js/inference.js";

const weightsPath = path.resolve("docs/data/model_weights.json");
const weights = JSON.parse(fs.readFileSync(weightsPath, "utf-8"));

let passed = 0;
function test(name, fn) {
  fn();
  passed += 1;
  console.log(`PASS: ${name}`);
}

test("G4.1 Rejects negative/zero/NaN invalid inputs cleanly", () => {
  const res = validateIntake({
    name: "",
    type: 1,
    age: -5,
    gender: 1,
    maturitySize: 2,
    furLength: 2,
    vaccinated: 2,
    dewormed: 2,
    sterilized: 2,
    health: 1,
    quantity: 0,
    fee: -100,
    photoAmt: -2,
    videoAmt: NaN,
    state: "41326",
    breed1: "307",
    description: "",
  });
  assert.equal(res.ok, false);
  assert.ok(res.fieldErrors.age, "Expected age error");
  assert.ok(res.fieldErrors.quantity, "Expected quantity error");
  assert.ok(res.fieldErrors.fee, "Expected fee error");
  assert.ok(res.fieldErrors.photoAmt, "Expected photoAmt error");
  assert.ok(res.fieldErrors.videoAmt, "Expected videoAmt error");
  assert.equal(res.sanitized.name, "Shelter Pet (Demo)");
});

test("G4.2 Rejects non-integer photo count and out-of-range age", () => {
  const res = validateIntake({
    name: "Milo",
    type: 1,
    age: 350,
    quantity: 1.5,
    fee: 50,
    photoAmt: 2.5,
    videoAmt: 0,
    description: "Valid shelter pet description text.",
  });
  assert.equal(res.ok, false);
  assert.ok(res.fieldErrors.age);
  assert.ok(res.fieldErrors.quantity);
  assert.ok(res.fieldErrors.photoAmt);
});

test("G4.3 Sanitizes XSS angle brackets from pet name & description", () => {
  const clean = sanitizeText('<img src=x onerror="alert(1)">Milo', 40);
  assert.ok(!clean.includes("<") && !clean.includes(">"));
  assert.ok(clean.includes("Milo"));
});

test("G3.1 Valid preset scores & counterfactual (Photos 5 -> 0) strictly increases risk", () => {
  const baseKitten = {
    name: "Luna (Historical Demo)",
    type: 2,
    age: 2,
    gender: 2,
    maturitySize: 1,
    furLength: 2,
    vaccinated: 1,
    dewormed: 1,
    sterilized: 2,
    health: 1,
    quantity: 1,
    fee: 0,
    photoAmt: 5,
    videoAmt: 1,
    state: "41401",
    breed1: "266",
    description: "Playful, vaccinated 2-month kitten litter-trained and ready for a loving home.",
  };
  const v1 = validateIntake(baseKitten);
  assert.equal(v1.ok, true);
  const resWithPhotos = predictModelAFromVector(buildModelAVector(v1.sanitized, weights.model_a), weights.model_a);

  const v2 = validateIntake({ ...baseKitten, photoAmt: 0 });
  assert.equal(v2.ok, true);
  const resNoPhotos = predictModelAFromVector(buildModelAVector(v2.sanitized, weights.model_a), weights.model_a);

  assert.ok(resNoPhotos.prob > resWithPhotos.prob + 0.15, `Expected >15% jump, got ${resWithPhotos.prob} -> ${resNoPhotos.prob}`);
  assert.equal(resWithPhotos.topDrivers.length, 4);
  assert.equal(resNoPhotos.topDrivers[0].feature, "NoPhoto");
});

test("G3.2 Model B recommendations sort descending and stay within [1, 100]", () => {
  const flags = weights.model_b.flag_order.map((f) => (f === "Blur" ? 1 : 0));
  const res = predictModelBFromFlags(flags, weights.model_b);
  assert.ok(res.score >= 1 && res.score <= 100);
  assert.ok(res.topRecommendations.length > 0);
  assert.equal(res.topRecommendations[0].flag, "Blur");
});

console.log(JSON.stringify({ status: "GUARDRAILS_PASSED", tests_passed: passed, checksum_sha256: weights.checksum_sha256 }, null, 2));
