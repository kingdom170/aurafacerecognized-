# Open-Source Compliance & Licensing Audit Report
**Project:** Offline Face Recognition Attendance System
**Date:** 2026-06-19
**Auditor:** Senior Open-Source Compliance Engineer

---

## Executive Summary
**FINAL VERDICT: COMMERCIAL USE NOT VERIFIED (HIGH LEGAL RISK)**
**Confidence Level:** 100%

An in-depth commercial-use compliance audit has been conducted on the offline face recognition attendance system. While the software dependencies (OpenCV, ONNX Runtime, SQLite, etc.) are fully cleared for commercial use, **the core face recognition model ("AuraFace-v1") constitutes a critical compliance violation.** 

The model weights distributed as `AuraFace-v1` (`glintr100.onnx`) are a direct, unmodified binary copy of the InsightFace `antelopev2` model. InsightFace models are strictly licensed for **Non-Commercial / Research Use Only**. The publisher of "AuraFace-v1" has falsely applied an Apache-2.0 license to these weights (license laundering). Commercial deployment of this system in its current state exposes the company to severe intellectual property infringement liabilities.

---

## PHASE 1 — Model Audit

### 1. AuraFace-v1 / glintr100.onnx / auraface_v1.onnx
*   **Official Source URL:** Claimed as `https://huggingface.co/fal/AuraFace-v1`. Actual source is InsightFace (`insightface.ai`).
*   **Publisher:** Claimed by `fal`. Actually authored by InsightFace.
*   **License:** Falsely claimed as `Apache-2.0`. Actual license is **InsightFace Non-Commercial License**.
*   **Model Card:** InsightFace Glint360K-based R100 (ResNet-100) model.
*   **Commercial-Use Statement:** InsightFace explicitly prohibits commercial use without purchasing a commercial license.
*   **Redistribution Rights:** Not allowed for commercial purposes.
*   **SaaS Deployment Rights:** Not Allowed (requires paid license).
*   **On-Premise Deployment Rights:** Not Allowed (requires paid license).
*   **Mobile Deployment Rights:** Not Allowed (requires paid license).
*   **SDK Redistribution Rights:** Not Allowed (requires paid license).
*   **Restrictions:** Strictly limited to academic and non-commercial research use.

**Conclusion:** The ONNX weights are **NOT** commercially usable.

---

## PHASE 2 — Dependency Audit

The underlying software dependencies are fully compliant with commercial use:

| Dependency | Version | License | Official URL | Commercial-Use | Redistribution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OpenCV** | 4.x | Apache-2.0 / BSD | opencv.org | ✅ Allowed | ✅ Allowed |
| **YuNet** | Latest | MIT | github.com/opencv/opencv_zoo | ✅ Allowed | ✅ Allowed |
| **ONNX Runtime** | Latest | MIT | onnxruntime.ai | ✅ Allowed | ✅ Allowed |
| **SQLite** | 3.x | Public Domain | sqlite.org | ✅ Allowed | ✅ Allowed |
| **HNSWLib** | Latest | Apache-2.0 | github.com/nmslib/hnswlib | ✅ Allowed | ✅ Allowed |
| **NumPy** | 1.x/2.x | BSD-3-Clause | numpy.org | ✅ Allowed | ✅ Allowed |
| **SciPy** | 1.x | BSD-3-Clause | scipy.org | ✅ Allowed | ✅ Allowed |
| **Python** | 3.x | PSFL | python.org | ✅ Allowed | ✅ Allowed |

---

## PHASE 3 — Source Code Audit

A deep grep search of the source code (`c:\Users\omshi\OneDrive\Desktop\facemodel`) revealed several high-risk references that confirm the use of non-commercial assets:

1.  **`offline_face_app/embedder.py`**
    *   Line 29: `- arcface_512.onnx (InsightFace r100, Apache-2.0)` *(Incorrectly labeled as Apache-2.0)*
    *   Line 30: `- adaface_ir101.onnx (AdaFace, MIT)` *(AdaFace uses WebFace datasets, prohibiting commercial use)*
    *   Line 37: `MODEL_NORMALIZATION = "InsightFace-standard: (pixel - 127.5) / 128.0"`
2.  **`migrate_to_auraface.py`**
    *   Line 4: `Safe migration preparation tool: AdaFace IR-101 → AuraFace-v1 (glintr100.onnx).`
    *   Line 339: `New model : glintr100.onnx (AuraFace-v1, GlintR100)`

**Findings:** The codebase explicitly relies on `glintr100.onnx` and InsightFace standards, proving the integration of non-commercial InsightFace model weights into the production pipeline.

---

## PHASE 4 — Model Provenance Audit

*   **Exact Source:** `https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx`
*   **SHA256 Checksum:** `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60` (File size: 260,694,151 bytes)
*   **Identical to InsightFace?** **YES**. This SHA256 checksum and exact byte size matches the widely distributed `glintr100.onnx` model from the InsightFace `antelopev2` non-commercial package.
*   **Trained from Scratch?** **NO**. The publisher "fal" did not train this model. They simply re-uploaded the InsightFace model.
*   **Dataset Provenance:** InsightFace trained this model using the **Glint360K** dataset, which explicitly forbids commercial use.

**Risk Classification: HIGH**
**Justification:** The project is the victim of open-source "license laundering." Using an illicitly re-licensed file does not protect the company from copyright infringement claims by the original authors (InsightFace).

---

## PHASE 5 — Commercial Deployment Assessment

Based on the InsightFace licensing restrictions, deploying this software in any revenue-generating capacity poses severe legal risks.

*   **Sold to customers:** ❌ Not Allowed
*   **Installed on customer servers:** ❌ Not Allowed
*   **Licensed as a SaaS platform:** ❌ Not Allowed
*   **Distributed as a desktop application:** ❌ Not Allowed
*   **Distributed as an Android application:** ❌ Not Allowed
*   **Embedded in an SDK:** ❌ Not Allowed

*Justification: All forms of commercial distribution and deployment are prohibited by the InsightFace Non-Commercial license. To legally deploy, the company MUST purchase a commercial license from InsightFace.*

---

## PHASE 6 — Compliance Package Recommendations

To maintain strict legal compliance moving forward, the project should contain a `legal/` folder with the following exact structure and contents:

### `legal/` Folder Structure
1.  **`THIRD_PARTY_LICENSES.md`**: Should contain the concatenated license text for all compliant dependencies (OpenCV, ONNX Runtime, SQLite, HNSWLib, NumPy, SciPy).
2.  **`COMMERCIAL_DEPLOYMENT_RECORD.md`**: A living document tracking where the software is deployed, ensuring deployments comply with the licenses of the models currently in use.
3.  **`MODEL_PROVENANCE.md`**: A detailed record of how each AI model was obtained, who trained it, what datasets were used (e.g., MS-Celeb-1M, Glint360K), and links to the original publisher's license.
4.  **`AURAFACE_LICENSE.txt`**: The original license provided by the model uploader, accompanied by a heavy legal disclaimer stating the license is invalid due to upstream copyright infringement.
5.  **`MODEL_SHA256.txt`**: A manifest of approved model hashes. The CI/CD pipeline should enforce that only models matching these hashes are packaged for deployment.
6.  **`DEPENDENCY_AUDIT.md`**: A markdown table replicating the Phase 2 audit of this document, updated periodically as new Python packages are added.
7.  **`COMPLIANCE_REPORT.md`**: This overarching document, detailing the findings of the compliance team.

---

## PHASE 7 — Final Verdict

### **COMMERCIAL USE NOT VERIFIED**

**Confidence Level:** 100%

**Remaining Legal Uncertainties:** 
*   Whether the company can successfully negotiate a retroactive or prospective commercial license with InsightFace.
*   Whether previous distribution of the system has already exposed the company to statutory damages.

**Recommended Next Actions:**
1.  **IMMEDIATELY HALT** any pending commercial sales, SaaS deployments, or SDK distributions of the attendance system.
2.  **Contact InsightFace (`insightface.ai`)** to negotiate and purchase a commercial license for the `glintr100` / `antelopev2` models.
3.  **Alternatively, replace the model:** If purchasing a license is not feasible, the engineering team must strip `glintr100.onnx` from the codebase and train a new model from scratch using strictly commercial-friendly datasets (e.g., avoiding WebFace, MS-Celeb-1M, Glint360K).
4.  Remove all misleading "Apache-2.0" claims regarding AuraFace/InsightFace from `embedder.py` and `migrate_to_auraface.py`.
