from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import xml.etree.ElementTree as ET


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS}
ET.register_namespace("w", W_NS)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "docs" / "research_outputs" / "paper_2018_2025" / "cholera_nigeria_ml_paper_v2_final.docx"
OUT = PROJECT_ROOT / "docs" / "research_outputs" / "paper_2018_2025" / "cholera_nigeria_ml_paper_v3_revised.docx"

MONTH_LINES = [
    "Supplementary Table S2. Exact included surveillance periods in the descriptive panel.",
    "2018-07, 2018-09, 2018-10",
    "2021-06, 2021-07, 2021-08, 2021-09, 2021-10, 2021-11, 2021-12",
    "2022-01, 2022-02, 2022-04, 2022-05, 2022-06, 2022-07, 2022-08, 2022-09, 2022-10, 2022-11, 2022-12",
    "2023-01, 2023-02, 2023-03, 2023-04, 2023-05, 2023-06, 2023-07, 2023-08, 2023-09, 2023-11, 2023-12",
    "2024-01, 2024-02, 2024-03, 2024-04, 2024-05, 2024-06, 2024-07, 2024-08, 2024-09",
    "2025-02, 2025-03",
]

ACCOUNTING_LINES = [
    "Supplementary Table S3. Sample accounting across descriptive, forecast-ready, development, calibration, and held-out test datasets.",
    "Dataset stage | Positive rows | Negative rows | Total rows",
    "Full descriptive panel | 426 | 1,165 | 1,591",
    "Forecast-ready modeling panel | 377 | 992 | 1,369",
    "Search set | 234 | 691 | 925",
    "Calibration set | 33 | 115 | 148",
    "Held-out temporal test set | 110 | 186 | 296",
]

REPLACEMENTS = [
    (
        "Probabilistic Machine Learning for Climate-Sensitive Cholera Outbreak Risk Prediction in Nigeria: A State-Month Panel Study, 2018–2025",
        "Development and Temporal Evaluation of Machine-Learning Models for One-Month-Ahead Reported Cholera Activity in Nigerian States",
    ),
    (
        "Running title: Machine Learning Cholera Early Warning, Nigeria",
        "Running title: Temporal Prediction of Reported Cholera Activity in Nigeria",
    ),
    (
        "Keywords: cholera · machine learning · early warning · Nigeria · WASH · climate · CatBoost · Random Forest · outbreak prediction",
        "Keywords: cholera · reported cholera activity · machine learning · temporal validation · Nigeria · WASH · climate · calibration",
    ),
    (
        "Background: Cholera remains a recurrent public health emergency in Nigeria, driven by a combination of climatic, environmental, and structural vulnerability factors. Existing surveillance tools lack the subnational resolution and forward-looking predictive capacity needed for anticipatory preparedness.",
        "Background: Cholera remains a recurrent public health problem in Nigeria, shaped by climatic, environmental, and structural vulnerability factors. However, subnational retrospective prediction models for near-term reported cholera activity remain limited and are rarely evaluated transparently with temporal splits.",
    ),
    (
        "Methods: We constructed a state-month analytical panel for all 36 Nigerian states and the Federal Capital Territory (FCT) spanning January 2018 to early 2025 (43 monthly periods; 1,591 rows). The one-month-ahead binary outbreak outcome was derived from NCDC reports. Predictors included CHIRPS rainfall, ERA5 temperature and humidity, WHO/UNICEF JMP WASH indicators, WorldPop population estimates, state-level poverty rates, and JRC Global Surface Water metrics. Temporal outbreak-history features and interaction terms were engineered. Seven machine learning model families were trained using rolling time-aware cross-validation and evaluated on a held-out test set (n = 296; 110 positives).",
        "Methods: We constructed a state-month panel for Nigeria’s 36 states and the Federal Capital Territory using 43 non-contiguous surveillance periods between July 2018 and March 2025 (1,591 descriptive rows). The main predictive outcome was one-month-ahead reported cholera activity derived from NCDC reporting. After target shifting, the forecast-ready modeling panel contained 1,369 rows, partitioned into a development search set (925 rows), a calibration set (148 rows), and a held-out temporal test set (296 rows; 110 positives). Predictors included CHIRPS rainfall, ERA5 temperature and humidity, WHO/UNICEF JMP WASH indicators, WorldPop population estimates, state-level poverty rates, and JRC Global Surface Water metrics, together with temporal outbreak-history and interaction features. Seven machine-learning model families were compared under rolling time-aware validation; isotonic calibration was used in the selected operational workflow.",
    ),
    (
        "Results: The overall outbreak rate was 26.78% (426/1,591 rows; 41,898 total cases). Outbreak activity was concentrated in the North-West (41.2%) and North-East (40.7%), peaking in July?September. CatBoost achieved the best balanced F1 (0.556; recall 0.991, precision 0.387, ROC-AUC 0.668). Random Forest achieved the best ROC-AUC (0.677) and Logistic Regression the best average precision (0.611). Mean recall across seven models was 0.991. Outbreak-history features dominated predictive signal (Extra Trees grouped importance: 55.0%), followed by structural vulnerability (16.2%) and short-term climate (12.2%).",
        "Results: Reported cholera activity affected 426 of 1,591 descriptive rows (26.78%; 41,898 total cases) and was concentrated in the North-West (41.2%) and North-East (40.7%), peaking in July–September. In the final held-out model comparison, CatBoost achieved the highest F1 score (0.556), Random Forest the highest ROC-AUC (0.677), and Logistic Regression the highest average precision (0.611). For the selected calibrated operational model, recall was 0.891, precision 0.403, balanced accuracy 0.556, and the calibration Brier score on the calibration set was 0.161. Outbreak-history features contributed the largest predictive signal, followed by structural vulnerability and short-term climate. The prototype alert translation classified 30 of 37 states as critical, indicating high sensitivity but poor operational prioritisation.",
    ),
    (
        "Conclusions: A reproducible state-month ML pipeline can generate high-sensitivity cholera early-warning estimates for Nigeria. The models show moderate discrimination and very high recall, making them suitable for preparedness-oriented surveillance. The framework requires prospective validation before operational deployment.",
        "Conclusions: The models demonstrated modest ranking performance on a held-out temporal test set, but threshold-level specificity remained weak and the current alert scheme produced near-universal high-risk classifications. The study is best interpreted as a retrospective development and temporal evaluation exercise, not an operational early-warning deployment. Further work should clarify temporal gaps, compare simpler baselines, evaluate alternative outcome definitions, and validate prospectively before public-health use.",
    ),
    (
        "This study aimed to develop and evaluate a reproducible state-month machine learning pipeline for one-month-ahead cholera outbreak risk prediction across Nigeria's 37 administrative units, January 2018 to early 2025.",
        "This study aimed to develop and temporally evaluate a reproducible state-month machine-learning pipeline for one-month-ahead reported cholera activity across Nigeria’s 37 administrative units using the non-contiguous surveillance periods available between July 2018 and March 2025.",
    ),
    (
        "We conducted a retrospective ecological analysis using a state-month panel design. The unit of analysis was a single Nigerian state or FCT in a single calendar month. The study covered 37 administrative units across six geopolitical zones over 43 monthly periods, yielding 1,591 observed rows.",
        "We conducted a retrospective ecological analysis using a state-month panel design. The unit of analysis was a single Nigerian state or FCT in a single calendar month. The descriptive panel covered 37 administrative units across six geopolitical zones over 43 non-contiguous monthly periods, yielding 1,591 observed rows. Exact included periods are listed in Supplementary Table S2.",
    ),
    (
        "The outcome was a binary indicator of cholera outbreak status in the following calendar month (one-month-ahead prediction target). An outbreak month was defined as any state-month with at least one NCDC-confirmed or suspected cholera case. The panel contained 426 outbreak months (rate: 26.78%) and 41,898 total cases.",
        "The main predictive outcome was a binary indicator of reported cholera activity in the following calendar month, defined as whether a state-month recorded at least one suspected or confirmed cholera case in NCDC reporting. This definition captures reported activity rather than a formally declared outbreak. The descriptive panel contained 426 positive rows (26.78%) and 41,898 total reported cases.",
    ),
    (
        "Monthly state-level case counts and outbreak flags were extracted from NCDC epidemiological bulletins and WHO situation reports, January 2018 to early 2025 [NCDC, 2024; WHO, 2021].",
        "Monthly state-level case counts and outbreak flags were extracted from NCDC epidemiological bulletins and WHO situation reports spanning January 2018 to early 2025 [NCDC, 2024; WHO, 2021]. Only months with usable state-level information contributed to the 43 non-contiguous analytical periods retained in the descriptive panel.",
    ),
    (
        "All models were trained using rolling time-aware cross-validation to prevent data leakage. Missing values were imputed with fold-wise medians; categorical geography features were one-hot encoded; Logistic Regression inputs were robust-scaled; numeric outliers were quantile-clipped within training folds. Class imbalance was addressed via class weighting, with controlled majority undersampling applied to LightGBM folds. Classification thresholds were calibrated with an F-beta (β = 1.5) approach to prioritise recall.",
        "All models were trained using rolling time-aware cross-validation to reduce temporal leakage. Predictors at month t were used to predict reported cholera activity at month t+1. Missing values were imputed with fold-wise medians; categorical geography features were one-hot encoded; Logistic Regression inputs were robust-scaled; numeric outliers were quantile-clipped within training folds. Class imbalance was addressed via class weighting, with controlled majority undersampling applied to LightGBM folds. Threshold selection in the operational workflow used an F-beta (β = 1.5) criterion on the calibration set to prioritise recall.",
    ),
    (
        "Seven model families were evaluated in the final held-out comparison: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, a stacked ensemble (logistic meta-learner), and a weighted probability blend. Extra Trees was retained as a supplementary tree-based model for grouped feature-importance and ablation evidence. Final evaluation used a held-out time-based test set of 296 rows (110 positives, 186 negatives). Primary metrics: recall, F1, ROC-AUC, and average precision. Plain accuracy is reported but not used as the primary criterion.",
        "Seven model families were evaluated in the final held-out comparison: Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, a stacked ensemble (logistic meta-learner), and a weighted probability blend. Extra Trees was retained as a supplementary tree-based model for grouped feature-importance and ablation evidence. The forecast-ready panel of 1,369 rows was partitioned into a search set (925 rows), calibration set (148 rows), and held-out temporal test set (296 rows with 110 positives and 186 negatives). Primary metrics were recall, F1, ROC-AUC, and average precision. Plain accuracy is reported only as a contextual metric. Detailed sample accounting is provided in Supplementary Table S3.",
    ),
    (
        "Predicted probabilities were translated into a three-tier alert using the saved champion-model threshold from the January 2026 forecast workflow: CRITICAL (? 0.13), ELEVATED (? 0.065 and < 0.13), and LOW (< 0.065). These thresholds prioritise sensitivity for preparedness signalling. Alerts for the most recent forecast period were reported for all 37 units.",
        "Predicted probabilities were translated into a three-tier prototype alert scheme using the saved champion-model threshold from the January 2026 forecast workflow: CRITICAL (≥ 0.13), ELEVATED (≥ 0.065 and < 0.13), and LOW (< 0.065). These thresholds were selected for sensitivity-oriented demonstration rather than operational response deployment. Alerts for the most recent forecast period were reported for all 37 units as a prototype prioritisation exercise.",
    ),
    (
        "The final merged state-month panel comprised 1,591 rows across 37 administrative units and 43 monthly periods (January 2018 to early 2025). Of these, 426 rows (26.78%) were outbreak months totalling 41,898 cases. The modelling set contained 1,369 rows; the held-out advanced test set contained 296 rows (110 positives).",
        "The final descriptive panel comprised 1,591 rows across 37 administrative units and 43 non-contiguous monthly periods between July 2018 and March 2025. Of these, 426 rows (26.78%) recorded reported cholera activity, totalling 41,898 cases. After target shifting, the forecast-ready modeling panel contained 1,369 rows, including a held-out temporal test subset of 296 rows (110 positives).",
    ),
    (
        "The prototype alert system applied to the most recent forecast period classified 30 of 37 states as CRITICAL (probability ? 0.13), six as ELEVATED (0.065?0.129), and one as LOW (< 0.065). The highest individual modelled probability was 0.500. CRITICAL states included Bayelsa, Delta, Rivers, Akwa Ibom, Abia, Kogi, Nasarawa, Zamfara, Benue, Borno, and Kano, among others. The high proportion of CRITICAL classifications reflects the recall-optimised threshold design and elevated underlying outbreak prevalence, and should be interpreted as a preparedness signal rather than a confirmed outbreak notification.",
        "The prototype alert translation applied to the most recent forecast period classified 30 of 37 states as CRITICAL (probability ≥ 0.13), six as ELEVATED (0.065–0.129), and one as LOW (< 0.065). The highest individual modelled probability was 0.500. CRITICAL states included Bayelsa, Delta, Rivers, Akwa Ibom, Abia, Kogi, Nasarawa, Zamfara, Benue, Borno, and Kano, among others. This result demonstrates that the current thresholding scheme is highly sensitive but poorly discriminating and should not yet be interpreted as an operationally useful response trigger.",
    ),
    (
        "This study presents a reproducible state-month machine learning pipeline for one-month-ahead cholera outbreak prediction across Nigeria. Principal findings span four domains: descriptive epidemiology, comparative profiling, predictive feature structure, and model performance.",
        "This study presents a retrospective state-month machine-learning development and temporal evaluation pipeline for one-month-ahead reported cholera activity across Nigeria. Principal findings span four domains: descriptive epidemiology, comparative profiling, predictive feature structure, and model performance.",
    ),
    (
        "The high-recall, moderate-precision profile is operationally appropriate for preparedness planning where the cost of missing an outbreak substantially exceeds the cost of a false alarm. Operational deployment would require user communication about expected false-alarm rates and secondary triage via clinical surveillance or environmental sampling before resource-intensive response activation.",
        "The high-recall, moderate-precision profile does not yet justify operational deployment. The selected threshold produces substantial false-alert burden, so any future preparedness application would require clearer operational cost criteria, stronger probability calibration assessment, comparison against simpler baselines, and secondary triage through surveillance trend review before resource-intensive response activation.",
    ),
    (
        "A reproducible state-month machine learning pipeline can generate high-sensitivity cholera early-warning estimates across Nigeria's 37 administrative units. Descriptive evidence confirms strong northern spatial concentration, rainy-season seasonality peaking in July–August, and a severity distribution in which a minority of outbreak months account for the overwhelming majority of total cases. Predictive evidence shows that outbreak-history features dominate signal structure, with structural vulnerability providing meaningful secondary signal and climate contributing complementary but more modest value. CatBoost produced the best balanced F1 (0.556), Random Forest the best ROC-AUC (0.677), and Logistic Regression the best average precision (0.611), with mean recall of 0.991 across seven model families. The framework is best described as a high-sensitivity early-warning prototype rather than a high-accuracy operational system, and requires prospective validation and integration with national surveillance infrastructure before deployment.",
        "This study developed and temporally evaluated machine-learning models for one-month-ahead reported cholera activity across Nigeria’s 37 administrative units. Descriptive evidence confirms strong northern concentration, rainy-season seasonality peaking in July–September, and a severity distribution in which a minority of positive months account for the overwhelming majority of cases. Predictive evidence shows that outbreak-history features contribute the largest signal, with structural vulnerability providing secondary signal and climate contributing more modest incremental value. CatBoost produced the highest F1 score (0.556), Random Forest the highest ROC-AUC (0.677), and Logistic Regression the highest average precision (0.611). However, threshold-level specificity remained weak and the prototype alert translation classified most states as high risk. The framework should therefore be interpreted as a retrospective development study and prototype alert translation, requiring further baseline comparison, alternative outcome testing, calibration assessment, and prospective validation before public-health deployment.",
    ),
]


def paragraph_text(paragraph: ET.Element) -> str:
    return "".join(text.text or "" for text in paragraph.findall(".//w:t", NS))


def set_paragraph_text(paragraph: ET.Element, text: str) -> None:
    paragraph_props = paragraph.find("w:pPr", NS)
    for child in list(paragraph):
        if child is not paragraph_props:
            paragraph.remove(child)

    if not text:
        return

    run = ET.Element(f"{{{W_NS}}}r")
    text_node = ET.SubElement(run, f"{{{W_NS}}}t")
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        text_node.set(f"{{{XML_NS}}}space", "preserve")
    text_node.text = text
    paragraph.append(run)


def make_paragraph(text: str) -> ET.Element:
    paragraph = ET.Element(f"{{{W_NS}}}p")
    set_paragraph_text(paragraph, text)
    return paragraph


def insert_paragraphs_before(body: ET.Element, marker: str, lines: list[str]) -> None:
    children = list(body)
    for index, child in enumerate(children):
        if child.tag == f"{{{W_NS}}}p" and paragraph_text(child).strip() == marker:
            for line in reversed(lines):
                body.insert(index, make_paragraph(line))
            return
    raise ValueError(f"Marker paragraph not found: {marker}")


def main() -> None:
    with ZipFile(SRC, "r") as source_zip:
        root = ET.fromstring(source_zip.read("word/document.xml"))
        file_bytes = {info.filename: source_zip.read(info.filename) for info in source_zip.infolist()}

    changed = 0
    for paragraph in root.findall(".//w:p", NS):
        text = paragraph_text(paragraph)
        for old, new in REPLACEMENTS:
            if text == old:
                set_paragraph_text(paragraph, new)
                changed += 1
                break

    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("No document body found")

    insert_paragraphs_before(body, "References", MONTH_LINES + [""] + ACCOUNTING_LINES + [""])

    file_bytes["word/document.xml"] = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with ZipFile(OUT, "w", ZIP_DEFLATED) as output_zip:
        for name, data in file_bytes.items():
            output_zip.writestr(name, data)

    print(f"Created {OUT}")
    print(f"Changed paragraphs: {changed}")


if __name__ == "__main__":
    main()
