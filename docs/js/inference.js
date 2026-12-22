/**
 * PawFund Studio - Pure Browser Inference Engine (Zero Backend / Zero API Cost)
 * Mirrors the exact mathematical pipeline exported by the Public Kaggle Notebook
 * (`pawfund-studio-ml-engine`). Verified by `tests/parity_test.mjs` (< 1e-6 diff).
 */

export const INTAKE_LIMITS = Object.freeze({
  age: { min: 0, max: 240, integer: false, label: "Age (Months)" },
  quantity: { min: 1, max: 20, integer: true, label: "Quantity" },
  fee: { min: 0, max: 2000, integer: false, label: "Adoption Fee (RM)" },
  photoAmt: { min: 0, max: 30, integer: true, label: "Photos Uploaded" },
  videoAmt: { min: 0, max: 10, integer: true, label: "Videos Uploaded" },
});

export function sanitizeText(value, maxLen = 2000) {
  return String(value ?? "")
    .replace(/[<>]/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLen);
}

/**
 * Strict client-side input guardrail (Gate G4).
 * Rejects negative, NaN, non-integer (where required), or out-of-range values
 * instead of silently computing or rendering corrupt profiles (e.g. "Age: -5 mo").
 */
export function validateIntake(raw) {
  const errors = [];
  const warnings = [];
  const fieldErrors = {};

  const rawName = sanitizeText(raw?.name, 40);
  if (!rawName) {
    warnings.push('Pet Name is empty — using fallback label "Shelter Pet (Demo)" on PawCard.');
  }

  const parsedNums = {};
  for (const [key, rule] of Object.entries(INTAKE_LIMITS)) {
    const rawVal = raw?.[key];
    const isBlank = rawVal === "" || rawVal === null || rawVal === undefined;
    const num = Number(rawVal);
    if (isBlank || !Number.isFinite(num)) {
      const msg = `${rule.label} must be a valid number between ${rule.min} and ${rule.max}.`;
      errors.push(msg);
      fieldErrors[key] = msg;
      continue;
    }
    if (rule.integer && !Number.isInteger(num)) {
      const msg = `${rule.label} must be a whole number (${rule.min}–${rule.max}).`;
      errors.push(msg);
      fieldErrors[key] = msg;
      continue;
    }
    if (num < rule.min || num > rule.max) {
      const msg = `${rule.label} (${num}) is out of range — enter a value between ${rule.min} and ${rule.max}.`;
      errors.push(msg);
      fieldErrors[key] = msg;
      continue;
    }
    parsedNums[key] = num;
  }

  const description = sanitizeText(raw?.description, 2000);
  if (description.length < 10) {
    warnings.push("Short or empty description (< 10 chars) reduces donor context and increases risk.");
  }

  const sanitized = {
    name: rawName || "Shelter Pet (Demo)",
    type: Number(raw?.type) === 2 ? 2 : 1,
    age: parsedNums.age ?? 0,
    gender: [1, 2, 3].includes(Number(raw?.gender)) ? Number(raw.gender) : 1,
    maturitySize: Math.min(4, Math.max(1, Number(raw?.maturitySize ?? 2) || 2)),
    furLength: Math.min(3, Math.max(1, Number(raw?.furLength ?? 2) || 2)),
    vaccinated: Number(raw?.vaccinated) === 1 ? 1 : 2,
    dewormed: Number(raw?.dewormed) === 1 ? 1 : 2,
    sterilized: Number(raw?.sterilized) === 1 ? 1 : 2,
    health: [1, 2, 3].includes(Number(raw?.health)) ? Number(raw.health) : 1,
    quantity: parsedNums.quantity ?? 1,
    fee: parsedNums.fee ?? 0,
    photoAmt: parsedNums.photoAmt ?? 0,
    videoAmt: parsedNums.videoAmt ?? 0,
    state: String(raw?.state ?? "other"),
    breed1: String(raw?.breed1 ?? "other"),
    description,
  };

  return {
    ok: errors.length === 0,
    errors,
    warnings,
    fieldErrors,
    sanitized,
  };
}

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

const FEATURE_LABELS = Object.freeze({
  IsCat: "Species (Cat)",
  AgeLog: "Pet Age",
  IsSenior: "Senior Age (≥60 mo)",
  IsBaby: "Young Kitten/Puppy (≤3 mo)",
  GenderMale: "Male Gender",
  GenderFemale: "Female Gender",
  MaturitySize: "Adult Size",
  FurLength: "Fur Length",
  VaccinatedYes: "Vaccinated",
  DewormedYes: "Dewormed",
  SterilizedYes: "Sterilized",
  HealthInjury: "Health / Injury Status",
  QuantityLog: "Litter / Group Quantity",
  FeeLog: "Adoption Fee",
  FeeZero: "Zero Adoption Fee",
  PhotoAmtLog: "Number of Photos",
  NoPhoto: "Zero Photos Uploaded",
  HasVideo: "Video Uploaded",
  DescLenLog: "Description Detail",
  HasDesc: "Has Description",
});

export function predictModelAFromVector(xVec, modelA) {
  let z = modelA.intercept;
  const contributions = [];
  for (let i = 0; i < xVec.length; i++) {
    const std = modelA.std[i] === 0 ? 1.0 : modelA.std[i];
    const scaled = (xVec[i] - modelA.mean[i]) / std;
    const contrib = scaled * modelA.coefficients[i];
    z += contrib;
    const fname = modelA.feature_order[i];
    contributions.push({
      feature: fname,
      label: FEATURE_LABELS[fname] || fname.replace("_", " "),
      contribution: contrib,
    });
  }
  const calibratedLogit = modelA.calibration.a * z + modelA.calibration.b;
  const prob = 1.0 / (1.0 + Math.exp(-calibratedLogit));
  let tier = "Standard";
  if (prob >= modelA.tiers.high) tier = "High Urgency";
  else if (prob >= modelA.tiers.medium) tier = "Medium Urgency";

  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  const topDrivers = contributions.slice(0, 4).map((d) => ({
    feature: d.feature,
    label: d.label,
    contribution: Number(d.contribution.toFixed(4)),
    direction: d.contribution >= 0 ? "increases_risk" : "reduces_risk",
  }));

  return { prob, tier, rawLogit: z, topDrivers };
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
