/**
 * PawFund Studio v2.0.0 - Pure Browser-Native ML Inference Engine
 * Zero Backend / Zero API Cost ($0.00 hosting & inference).
 * Mirrors the exact Compact LightGBM JSON-tree & 128x128 Pixel-CV pipeline
 * exported by Public Kaggle Notebook `pawfund-studio-ml-engine` (Version 3).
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
    breed2: String(raw?.breed2 ?? "0"),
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

const LEXICON_PATTERNS = {
  KwUrgent: /\b(urgent|asap|emergency|immediately|rescue|stray|abandoned|dumped)\b/i,
  KwMedical: /\b(vet|clinic|injury|injured|sick|treatment|surgery|dental|medication|foster|recovering)\b/i,
  KwFriendly: /\b(friendly|gentle|playful|sweet|affectionate|loving|calm|cute|adorable|active)\b/i,
  KwTrained: /\b(litter|toilet|house|potty|trained|obedient|indoor|leash)\b/i,
  KwContact: /\b(whatsapp|call|sms|pm|contact|01\d|email|fb|facebook)\b/i,
};

export function extractTextSignals(desc) {
  const sClean = String(desc ?? "").trim();
  const words = sClean ? sClean.split(/\s+/).filter(Boolean) : [];
  const nChars = Math.min(2000, sClean.length);
  const nWords = words.length;
  let nExclam = 0;
  let alphaTotal = 0;
  let upperTotal = 0;
  for (let i = 0; i < sClean.length; i++) {
    const ch = sClean[i];
    if (ch === "!") nExclam++;
    if (/[A-Za-z]/.test(ch)) {
      alphaTotal++;
      if (ch >= "A" && ch <= "Z") upperTotal++;
    }
  }
  nExclam = Math.min(20, nExclam);
  const upperRatio = alphaTotal > 0 ? Math.min(1.0, upperTotal / alphaTotal) : 0.0;

  const out = {
    DescLenLog: Math.log1p(nChars),
    HasDesc: nChars > 10 ? 1.0 : 0.0,
    DescWordLog: Math.log1p(nWords),
    DescExclamLog: Math.log1p(nExclam),
    DescUpperRatio: upperRatio,
  };
  for (const [k, re] of Object.entries(LEXICON_PATTERNS)) {
    out[k] = re.test(sClean) ? 1.0 : 0.0;
  }
  return out;
}

export function buildModelAVector(input, modelA) {
  const age = Math.min(240, Math.max(0, Number(input.age ?? 0)));
  const fee = Math.min(2000, Math.max(0, Number(input.fee ?? 0)));
  const qty = Math.min(20, Math.max(1, Number(input.quantity ?? 1)));
  const photoAmt = Math.min(30, Math.max(0, Number(input.photoAmt ?? 0)));
  const videoAmt = Math.min(10, Math.max(0, Number(input.videoAmt ?? 0)));
  const vax = Number(input.vaccinated) === 1 ? 1.0 : 0.0;
  const deworm = Number(input.dewormed) === 1 ? 1.0 : 0.0;
  const steril = Number(input.sterilized) === 1 ? 1.0 : 0.0;
  const breed2 = String(input.breed2 ?? "0");

  const map = {
    IsCat: Number(input.type) === 2 ? 1.0 : 0.0,
    AgeLog: Math.log1p(age),
    IsSenior: age >= 60 ? 1.0 : 0.0,
    IsBaby: age <= 3 ? 1.0 : 0.0,
    GenderMale: Number(input.gender) === 1 ? 1.0 : 0.0,
    GenderFemale: Number(input.gender) === 2 ? 1.0 : 0.0,
    MaturitySize: Math.min(4, Math.max(1, Number(input.maturitySize ?? 2))),
    FurLength: Math.min(3, Math.max(1, Number(input.furLength ?? 2))),
    VaccinatedYes: vax,
    DewormedYes: deworm,
    SterilizedYes: steril,
    MedicalCareCount: vax + deworm + steril,
    HealthInjury: Number(input.health ?? 1) > 1 ? 1.0 : 0.0,
    QuantityLog: Math.log1p(qty),
    FeeLog: Math.log1p(fee),
    FeeZero: fee === 0 ? 1.0 : 0.0,
    FeePerPetLog: Math.log1p(fee / qty),
    PhotoAmtLog: Math.log1p(photoAmt),
    PhotosPerPetLog: Math.log1p(photoAmt / qty),
    NoPhoto: photoAmt === 0 ? 1.0 : 0.0,
    HasVideo: videoAmt > 0 ? 1.0 : 0.0,
    HasSecondBreed: !["0", "", "nan", "None"].includes(breed2) ? 1.0 : 0.0,
    ...extractTextSignals(input.description),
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
  MedicalCareCount: "Medical Care Completeness",
  HealthInjury: "Health / Injury Status",
  QuantityLog: "Litter / Group Quantity",
  FeeLog: "Adoption Fee",
  FeeZero: "Zero Adoption Fee",
  FeePerPetLog: "Fee Per Pet",
  PhotoAmtLog: "Number of Photos",
  PhotosPerPetLog: "Photos Per Pet",
  NoPhoto: "Zero Photos Uploaded",
  HasVideo: "Video Uploaded",
  HasSecondBreed: "Mixed / Second Breed",
  DescLenLog: "Description Length",
  HasDesc: "Has Description",
  DescWordLog: "Description Word Count",
  DescExclamLog: "Description Exclamations",
  DescUpperRatio: "Uppercase Emphasis",
  KwUrgent: "Urgent / Stray Keywords",
  KwMedical: "Medical / Foster Keywords",
  KwFriendly: "Friendly / Playful Keywords",
  KwTrained: "House / Litter Trained",
  KwContact: "Direct Contact Info",
});

export function evalPrunedTree(node, xVec) {
  let cur = node;
  while (cur.f !== undefined) {
    cur = xVec[cur.f] <= cur.t ? cur.l : cur.r;
  }
  return Number(cur.v);
}

/**
 * Evaluates Compact LightGBM JSON trees + Platt calibration (v2)
 * and computes exact tree-split path attribution for live explainability.
 */
export function predictModelAFromVector(xVec, modelA) {
  let z = 0.0;
  const featureContrib = new Array(xVec.length).fill(0.0);

  if (modelA.trees && modelA.trees.length > 0) {
    for (let t = 0; t < modelA.trees.length; t++) {
      let cur = modelA.trees[t];
      const pathFeatures = [];
      while (cur.f !== undefined) {
        pathFeatures.push(cur.f);
        cur = xVec[cur.f] <= cur.t ? cur.l : cur.r;
      }
      const leaf = Number(cur.v);
      z += leaf;
      if (pathFeatures.length > 0) {
        const share = leaf / pathFeatures.length;
        for (let k = 0; k < pathFeatures.length; k++) {
          featureContrib[pathFeatures[k]] += share;
        }
      }
    }
  } else {
    // Backwards compatibility with v1 linear schema
    z = modelA.intercept;
    for (let i = 0; i < xVec.length; i++) {
      const std = modelA.std[i] === 0 ? 1.0 : modelA.std[i];
      const contrib = ((xVec[i] - modelA.mean[i]) / std) * modelA.coefficients[i];
      z += contrib;
      featureContrib[i] = contrib;
    }
  }

  const calibratedLogit = modelA.calibration.a * z + modelA.calibration.b;
  const prob = 1.0 / (1.0 + Math.exp(-calibratedLogit));
  let tier = "Standard";
  if (prob >= modelA.tiers.high) tier = "High Urgency";
  else if (prob >= modelA.tiers.medium) tier = "Medium Urgency";

  const drivers = modelA.feature_order.map((fname, idx) => ({
    feature: fname,
    label: FEATURE_LABELS[fname] || fname.replace("_", " "),
    contribution: featureContrib[idx],
  }));
  drivers.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  const topDrivers = drivers.slice(0, 4).map((d) => ({
    feature: d.feature,
    label: d.label,
    contribution: Number(d.contribution.toFixed(4)),
    direction: d.contribution >= 0 ? "increases_risk" : "reduces_risk",
  }));

  return { prob, tier, rawLogit: z, topDrivers };
}

/**
 * Default neutral pixel-CV profile used when no photo is uploaded yet in Tab 2.
 */
export const DEFAULT_PIXEL_FEATURES = Object.freeze({
  ImgLogArea: Math.log1p(640 * 480),
  ImgAspectRatio: 640 / 480,
  ImgIsPortrait: 0.0,
  ImgMeanLuma: 0.48,
  ImgStdLuma: 0.24,
  ImgLaplacianVarLog: 3.1,
  ImgCenterSharpRatio: 1.05,
  ImgMeanSat: 0.28,
});

/**
 * Computes the exact 8 real pixel-level CV features on a 128x128 RGBA buffer
 * (from HTML5 Canvas `ctx.getImageData(0, 0, 128, 128)`), matching Python PIL/NumPy math.
 */
export function extractPixelFeaturesFromRGBA(rgba, origWidth, origHeight, size = 128) {
  const n = size * size;
  const luma = new Float64Array(n);
  let sumLuma = 0.0;
  let sumSat = 0.0;

  for (let i = 0; i < n; i++) {
    const off = i * 4;
    const r = rgba[off] / 255.0;
    const g = rgba[off + 1] / 255.0;
    const b = rgba[off + 2] / 255.0;
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    luma[i] = y;
    sumLuma += y;

    const cmax = Math.max(r, g, b);
    const cmin = Math.min(r, g, b);
    sumSat += cmax > 1e-6 ? (cmax - cmin) / cmax : 0.0;
  }

  const meanLuma = sumLuma / n;
  const meanSat = sumSat / n;
  let varLuma = 0.0;
  for (let i = 0; i < n; i++) {
    const d = luma[i] - meanLuma;
    varLuma += d * d;
  }
  const stdLuma = Math.sqrt(varLuma / n);

  // 4-neighbor discrete Laplacian on interior (size-2) x (size-2)
  const inner = size - 2;
  const lapCount = inner * inner;
  const lap = new Float64Array(lapCount);
  let sumLap = 0.0;
  let idx = 0;
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const val =
        luma[(y - 1) * size + x] +
        luma[(y + 1) * size + x] +
        luma[y * size + (x - 1)] +
        luma[y * size + (x + 1)] -
        4.0 * luma[y * size + x];
      lap[idx++] = val;
      sumLap += val;
    }
  }
  const meanLap = sumLap / lapCount;
  let lapVarSum = 0.0;
  for (let i = 0; i < lapCount; i++) {
    const d = lap[i] - meanLap;
    lapVarSum += d * d;
  }
  const lapVar = lapVarSum / lapCount;

  // Center crop [31:95, 31:95] inside 126x126 laplacian grid
  let cSum = 0.0;
  let cCount = 0;
  for (let y = 31; y < Math.min(95, inner); y++) {
    for (let x = 31; x < Math.min(95, inner); x++) {
      cSum += lap[y * inner + x];
      cCount++;
    }
  }
  const cMean = cCount > 0 ? cSum / cCount : 0.0;
  let cVarSum = 0.0;
  for (let y = 31; y < Math.min(95, inner); y++) {
    for (let x = 31; x < Math.min(95, inner); x++) {
      const d = lap[y * inner + x] - cMean;
      cVarSum += d * d;
    }
  }
  const cVar = cCount > 0 ? cVarSum / cCount : 0.0;
  const centerRatio = Math.min(5.0, Math.max(0.0, (cVar + 1e-6) / (lapVar + 1e-6)));

  const w = Math.max(1, Number(origWidth || size));
  const h = Math.max(1, Number(origHeight || size));
  return {
    ImgLogArea: Math.log1p(w * h),
    ImgAspectRatio: Math.min(4.0, Math.max(0.25, w / h)),
    ImgIsPortrait: h > w ? 1.0 : 0.0,
    ImgMeanLuma: meanLuma,
    ImgStdLuma: stdLuma,
    ImgLaplacianVarLog: Math.log1p(lapVar * 10000.0),
    ImgCenterSharpRatio: centerRatio,
    ImgMeanSat: meanSat,
  };
}

export function predictModelBFromVector(xVec, modelB) {
  let score = 0.0;
  for (let t = 0; t < modelB.trees.length; t++) {
    score += evalPrunedTree(modelB.trees[t], xVec);
  }
  const [lo, hi] = modelB.clip;
  return Math.min(hi, Math.max(lo, score));
}

export function predictModelB(flagVec, pixelFeatures, modelB) {
  const px = pixelFeatures || DEFAULT_PIXEL_FEATURES;
  const pxVec = modelB.pixel_features.map((k) => Number(px[k] ?? DEFAULT_PIXEL_FEATURES[k] ?? 0.0));
  const fullVec = [...flagVec.map((v) => (v ? 1.0 : 0.0)), ...pxVec];
  const score = predictModelBFromVector(fullVec, modelB);

  const recommendations = [];
  // Real Pixel-CV diagnostics (when a photo is analyzed)
  if (pixelFeatures) {
    if (px.ImgLaplacianVarLog < 2.2) {
      recommendations.push({
        flag: "Pixel Sharpness",
        action: "Photo appears blurry (low Laplacian sharpness) — retake in brighter light with steady focus",
        estimatedDelta: 2.5,
      });
    }
    if (px.ImgMeanLuma < 0.30) {
      recommendations.push({
        flag: "Exposure",
        action: "Photo is underexposed/dark — move near natural daylight so pet's face is clearly lit",
        estimatedDelta: 1.8,
      });
    } else if (px.ImgMeanLuma > 0.80) {
      recommendations.push({
        flag: "Exposure",
        action: "Photo is overexposed — avoid harsh direct flash or bright backlight",
        estimatedDelta: 1.4,
      });
    }
    if (px.ImgCenterSharpRatio < 0.85) {
      recommendations.push({
        flag: "Center Framing",
        action: "Background is sharper than center subject — center the pet's face and tap to focus",
        estimatedDelta: 1.6,
      });
    }
  }

  // Directional composition flag suggestions from validated Ridge coefficients
  const coefs = modelB.directional_ridge_coefs || [];
  for (let i = 0; i < modelB.flag_order.length; i++) {
    const name = modelB.flag_order[i];
    const coef = Number(coefs[i] ?? 0);
    const isOn = Number(flagVec[i]) === 1;
    if (!isOn && coef > 0.15) {
      recommendations.push({
        flag: name,
        action: `Include / improve "${name}"`,
        estimatedDelta: Number(coef.toFixed(2)),
      });
    } else if (isOn && coef < -0.15) {
      recommendations.push({
        flag: name,
        action: `Reduce / avoid "${name}"`,
        estimatedDelta: Number((-coef).toFixed(2)),
      });
    }
  }

  recommendations.sort((a, b) => b.estimatedDelta - a.estimatedDelta);
  return { score, topRecommendations: recommendations.slice(0, 3), pixelFeatures: px };
}
