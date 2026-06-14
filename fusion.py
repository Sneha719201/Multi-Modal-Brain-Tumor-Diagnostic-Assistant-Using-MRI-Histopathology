def fuse_results(mri_result, biopsy_result=None, burden=0):
    mri_class = mri_result["class"]
    mri_conf = mri_result["confidence"]

    if mri_class == "notumor":
        return {
            "final_diagnosis": "No tumor detected in MRI",
            "risk_level": "Low",
            "recommendation": "Routine monitoring suggested. Clinical confirmation required.",
            "overall_confidence": round(mri_conf * 100, 2)
        }

    if biopsy_result is None:
        risk = "Medium" if burden < 25 else "High"
        return {
            "final_diagnosis": f"MRI suggests {mri_class}",
            "risk_level": risk,
            "recommendation": "Biopsy confirmation recommended for stronger diagnostic reliability.",
            "overall_confidence": round(mri_conf * 100, 2)
        }

    biopsy_class = biopsy_result["class"]
    biopsy_conf = biopsy_result["confidence"]

    if biopsy_class == "malignant":
        risk = "High"
        recommendation = "Urgent specialist review recommended."
    else:
        risk = "Medium"
        recommendation = "Follow-up and clinical correlation recommended."

    fused_conf = (mri_conf * 0.55 + biopsy_conf * 0.45) * 100

    return {
        "final_diagnosis": f"MRI: {mri_class}; Biopsy: {biopsy_class}",
        "risk_level": risk,
        "recommendation": recommendation,
        "overall_confidence": round(fused_conf, 2)
    }
