/**
 * PawFund Studio - Pure Browser Inference Engine (Zero Backend / Zero API Cost)
 * Mirrors the exact mathematical pipeline exported by the Public Kaggle Notebook
 * (`pawfund-studio-ml-engine`). Verified by `tests/parity_test.mjs` (< 1e-6 diff).
 */

export function buildModelAVector(input, modelA) {
  const age = Math.min(240, Math.max(0, Number(input.age ?? 0)));
  const fee = Math.min(2000, Math.max(0, Number(input.fee ?? 0)));
  const qty = Math.min(20, Math.max(1, Number(input.quantity ?? 1)));
  const photoAmt = Math.min(30, Math.max(0, Number(input.photoAmt ?? 0)));
  const descLen = Math.min(2000, Math.max(0, String(input.description ?? "").length));

  const map = {
    IsCat: Number(input.type) === 2 ? 1.0 : 0.0,
    AgeLog: Math.log1p(age),
    IsSenior: age >= 60 ? 1.0 : 0.0,
    IsBaby: age <= 3 ? 1.0 : 0.0,
    GenderMale: Number(input.gender) === 1 ? 1.0 : 0.0,
    GenderFemale: Number(input.gender) === 2 ? 1.0 : 0.0,
    MaturitySize: Math.min(4, Math.max(1, Number(input.maturitySize ?? 2))),
    FurLength: Math.min(3, Math.max(1, Number(input.furLength ?? 2))),
    VaccinatedYes: Number(input.vaccinated) === 1 ? 1.0 : 0.0,
    DewormedYes: Number(input.dewormed) === 1 ? 1.0 : 0.0,
    SterilizedYes: Number(input.sterilized) === 1 ? 1.0 : 0.0,
    HealthInjury: Number(input.health ?? 1) > 1 ? 1.0 : 0.0,
    QuantityLog: Math.log1p(qty),
    FeeLog: Math.log1p(fee),
    FeeZero: fee === 0 ? 1.0 : 0.0,
    PhotoAmtLog: Math.log1p(photoAmt),
    NoPhoto: photoAmt === 0 ? 1.0 : 0.0,
    HasVideo: Number(input.videoAmt ?? 0) > 0 ? 1.0 : 0.0,
    DescLenLog: Math.log1p(descLen),
    HasDesc: descLen > 10 ? 1.0 : 0.0,
  };

  const stateStr = String(input.state ?? "");
  for (const s of modelA.top_states) {
    map[`State_${s}`] = stateStr === String(s) ? 1.0 : 0.0;
  }
  const breedStr = String(input.breed1 ?? "");
  for (const b of modelA.top_breeds) {
    map[`Breed_${b}`] = breedStr === String(b) ? 1.0 : 0.0;
  }

  return modelA.feature_order.map((f) => Number(map[f] ?? 0.0));
}

export function predictModelAFromVector(xVec, modelA) {
  let z = modelA.intercept;
  for (let i = 0; i < xVec.length; i++) {
    const std = modelA.std[i] === 0 ? 1.0 : modelA.std[i];
    const scaled = (xVec[i] - modelA.mean[i]) / std;
    z += scaled * modelA.coefficients[i];
  }
  const calibratedLogit = modelA.calibration.a * z + modelA.calibration.b;
  const prob = 1.0 / (1.0 + Math.exp(-calibratedLogit));
  let tier = "Standard";
  if (prob >= modelA.tiers.high) tier = "High Urgency";
  else if (prob >= modelA.tiers.medium) tier = "Medium Urgency";
  return { prob, tier, rawLogit: z };
}

export function predictModelBFromFlags(flagVec, modelB) {
  let score = modelB.intercept;
  for (let i = 0; i < flagVec.length; i++) {
    score += Number(flagVec[i] ? 1 : 0) * modelB.coefficients[i];
  }
  const [lo, hi] = modelB.clip;
  const clipped = Math.min(hi, Math.max(lo, score));

  // Assisted self-assessment recommendations (model-estimated associations only)
  const recommendations = [];
  for (let i = 0; i < flagVec.length; i++) {
    const name = modelB.flag_order[i];
    const coef = modelB.coefficients[i];
    const isOn = Number(flagVec[i]) === 1;
    if (!isOn && coef > 0.2) {
      recommendations.push({
        flag: name,
        action: `Include / improve "${name}"`,
        estimatedDelta: Number(coef.toFixed(2)),
      });
    } else if (isOn && coef < -0.2) {
      recommendations.push({
        flag: name,
        action: `Reduce / avoid "${name}"`,
        estimatedDelta: Number((-coef).toFixed(2)),
      });
    }
  }
  recommendations.sort((a, b) => b.estimatedDelta - a.estimatedDelta);
  return { score: clipped, topRecommendations: recommendations.slice(0, 3) };
}
