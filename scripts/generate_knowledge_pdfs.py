"""Generate structured multi-page agricultural reference PDFs for knowledge_base/."""
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

KB_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"


def _write_pdf(filename: str, title: str, subtitle: str, pages: list[list[tuple[str, str]]]) -> Path:
    KB_DIR.mkdir(parents=True, exist_ok=True)
    out_path = KB_DIR / filename
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=title,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#104329"), spaceAfter=4)
    sub_style = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#4f6658"), spaceAfter=12)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#155b35"), spaceBefore=8, spaceAfter=4)
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14.5, spaceAfter=8)

    story = [Paragraph(title, title_style), Paragraph(subtitle, sub_style)]
    for page_idx, sections in enumerate(pages):
        if page_idx > 0:
            story.append(PageBreak())
        for heading, body in sections:
            story.append(Paragraph(heading, h2_style))
            story.append(Paragraph(body, body_style))
        story.append(Spacer(1, 6))
    doc.build(story)
    return out_path


def main():
    docs = [
        (
            "Tomato_Disease_Management_Guide.pdf",
            "Tomato Disease Management & Field Care Guide",
            "Reference compilation aligned with extension & IPM principles (India crop-care reference)",
            [
                [
                    ("1. Tomato Early Blight (Alternaria solani)",
                     "Early blight typically initiates on older, lower leaves as small dark-brown lesions that expand into characteristic concentric target-like rings surrounded by a yellow halo. Warm humid weather and overhead splash accelerate spread. Management prioritizes crop rotation away from solanaceous crops for 2-3 years, removal of severely infected lower foliage, mulching to reduce soil splash, and drip or furrow irrigation early in the day. Consult a local KVK or registered product label before selecting protectant fungicides."),
                    ("2. Tomato Late Blight (Phytophthora infestans)",
                     "Late blight produces water-soaked, pale green to dark brown blotches on leaves and stems; in cool moist mornings a fine white mycelial growth may appear on the underside of lesions. Because late blight spreads rapidly during prolonged leaf wetness, destroy infected volunteer plants immediately, avoid dense planting, and seek urgent local extension verification when choosing a registered oomycete fungicide."),
                ],
                [
                    ("3. Tomato Bacterial Spot & Septoria Leaf Spot",
                     "Bacterial spot causes small dark water-soaked specks on leaves and scabby lesions on fruit, favored by driving rain and contaminated seed or transplants. Use certified disease-free seed, sanitize pruning tools, and avoid working in wet canopies. Septoria leaf spot starts on lower leaves after fruit set with small circular spots bearing dark borders and tan centers containing tiny black pycnidia. Prune lower leaves, stake plants for airflow, and clear plant debris after harvest."),
                    ("4. Tomato Leaf Mold & Target Spot",
                     "Leaf mold thrives in high relative humidity (above 85%), particularly in polyhouses or shaded canopies, forming pale yellow upper spots and olive-green velvety growth underneath. Improve ventilation and reduce evening watering. Target spot causes necrotic concentric lesions on leaves and stems; remove fallen debris and rotate crops."),
                ],
                [
                    ("5. Tomato Viral Diseases & Mites",
                     "Tomato Yellow Leaf Curl Virus (TYLCV) is transmitted by whiteflies (Bemisia tabaci) and causes upward leaf curling, yellowing margins, and stunted new shoots. Tomato Mosaic Virus (ToMV) spreads mechanically through hands, tools, and infected debris. Neither viral disease can be cured once established; rogue symptomatic plants carefully, wash hands and tools with soap or trisodium phosphate, control vector populations using sticky traps and approved IPM measures, and select resistant hybrids. For two-spotted spider mites, inspect leaf undersides for fine webbing and stippling, maintain adequate plant hydration, and consult extension guidance for selective miticides."),
                ],
            ],
        ),
        (
            "Potato_Disease_Management_Guide.pdf",
            "Potato Disease Identification & Management Guide",
            "Field screening, sanitation, and integrated disease management reference",
            [
                [
                    ("1. Potato Early Blight (Alternaria solani)",
                     "Early blight on potato appears first on mature lower leaves as dark brown to black necrotic spots with concentric rings restricted by leaf veins. Nutrient stress, especially nitrogen deficiency, and alternating wet-dry cycles increase susceptibility. Maintain balanced fertilization, irrigate in the morning so foliage dries rapidly, and harvest only after vines have matured cleanly to protect tubers."),
                    ("2. Potato Late Blight (Phytophthora infestans)",
                     "Late blight is a high-risk disease capable of rapid defoliation and tuber rot during cool, cloudy, wet weather. Irregular water-soaked lesions expand rapidly with pale-green borders. Hill soil adequately around tubers to shield them from spores washing off foliage, inspect fields every 2-3 days during wet spells, and verify locally registered fungicide schedules with an agricultural extension officer."),
                ],
                [
                    ("3. Healthy Potato Monitoring & Post-Harvest Sanitation",
                     "Even when foliage appears healthy, inspect seed tubers before planting and discard any showing soft rot, dry lesions, or discoloration. Use certified seed tubers, remove cull piles near fields to eliminate overwintering inoculum, and rotate potatoes with non-solanaceous crops such as cereals or legumes for at least two seasons."),
                ],
            ],
        ),
        (
            "Orchard_and_Field_Crop_Diseases_Guide.pdf",
            "Orchard & Field Crop Disease Management Reference",
            "Covers Apple, Cherry, Corn, Grape, Citrus, Peach, Pepper, Squash & Strawberry",
            [
                [
                    ("1. Apple Diseases (Scab, Black Rot, Cedar Apple Rust)",
                     "Apple scab causes olive-green to dark velvety leaf spots and corky fruit lesions; rake and compost or destroy fallen leaves after leaf drop and prune canopies for light penetration. Apple black rot causes purple specks enlarging into frog-eye leaf spots and firm dark fruit rot; prune out dead wood and mummified fruit during dormancy. Cedar apple rust alternates between apple and juniper hosts; remove nearby juniper galls where practical and plant resistant cultivars."),
                    ("2. Cherry Powdery Mildew & Peach / Pepper Bacterial Spot",
                     "Powdery mildew covers young cherry leaves with white powdery growth and upward curling; prune water sprouts and overcrowded interior shoots. Bacterial spot on peach and bell pepper produces angular water-soaked spots that turn dark and drop out, leaving shot-holes. Use pathogen-free transplants, avoid overhead irrigation, and consult local label guidance for copper or approved bactericides."),
                ],
                [
                    ("3. Corn Foliar Diseases (Gray Leaf Spot, Common Rust, Northern Leaf Blight)",
                     "Corn Gray Leaf Spot (Cercospora zeae-maydis) produces rectangular tan-to-gray lesions bounded by parallel leaf veins. Common rust forms brick-red pustules scattered on upper and lower leaf surfaces, while Northern corn leaf blight (Setosphaeria turcica) produces long cigar-shaped gray-green to tan lesions (2.5 to 15 cm). Select adapted resistant hybrids, manage crop residue through rotation or tillage where erosion allows, and scout fields around tasseling."),
                    ("4. Grape Diseases & Berry/Legume Crop Hygiene (Blueberry, Raspberry, Soybean)",
                     "Grape black rot produces reddish-brown circular leaf spots with dark borders and black mummified berries; remove mummies during pruning and maintain open trellised canopies. Esca (Black Measles) shows interveinal tiger-striping on leaves; protect large pruning wounds and remove severely declining wood. Isariopsis leaf blight causes irregular brown necrotic blotches and premature defoliation. For Blueberry, Raspberry, and Soybean crops, maintain soil drainage, balanced mulch/fertility, drip irrigation, and weekly scouting of new foliage to sustain healthy stands."),
                ],
                [
                    ("5. Citrus HLB, Squash Powdery Mildew & Strawberry Leaf Scorch",
                     "Huanglongbing (Citrus greening) causes blotchy mottled leaves and lopsided bitter fruit and is vectored by Asian citrus psyllids. There is no chemical cure for HLB; use certified disease-free nursery stock, manage psyllid vectors via area-wide IPM, and remove confirmed infected trees. Squash powdery mildew produces white talcum-like colonies on both leaf surfaces; plant tolerant varieties and avoid excess nitrogen. Strawberry leaf scorch causes purplish-red blotches on older leaves; renovate beds after harvest and use drip irrigation."),
                ],
            ],
        ),
        (
            "Integrated_Pest_Management_Guide.pdf",
            "Integrated Pest Management (IPM) & Safe Agrochemical Stewardship",
            "Cultural, biological, and product-label safety standards for smallholder farms",
            [
                [
                    ("1. Core Principles of Integrated Pest Management",
                     "IPM combines prevention, regular field scouting, accurate identification, and least-hazardous interventions. Always begin with cultural controls: certified seed, resistant cultivars, balanced soil fertility, proper spacing for air movement, drip irrigation, tool disinfection, and timely removal of heavily diseased plant debris."),
                    ("2. Biological & Non-Chemical Options",
                     "Where locally approved and appropriate for the target pathogen, biological agents such as Trichoderma spp., Bacillus subtilis, or botanical extracts (such as neem-based formulations for certain soft-bodied pests) may be integrated into preventive schedules. Avoid unverified homemade mixtures whose pH or concentration can scorch leaves."),
                ],
                [
                    ("3. Safe Agrochemical Use & Product Label Compliance",
                     "Never guess or extrapolate pesticide dosage, dilution rate, spray interval, maximum seasonal applications, pre-harvest interval (PHI), or re-entry interval (REI) from a product brand name or from an AI screening prediction. Always read the locally registered product label for the exact crop and pest, verify active ingredients, wear label-specified personal protective equipment (PPE), avoid spraying in high wind or ahead of rain, protect water bodies, pollinators, children, and livestock, and consult your local agricultural extension officer or KVK."),
                ],
            ],
        ),
        (
            "Plant_Pathology_Field_Notes.pdf",
            "Plant Pathology Field Screening & Recovery Monitoring Notes",
            "Differentiating biotic vs abiotic symptoms and tracking crop recovery",
            [
                [
                    ("1. Screening Aid vs Laboratory Confirmation",
                     "Image-based convolutional neural network (CNN) classifiers recognize visual symptom patterns from leaf photographs. Model confidence reflects pattern similarity within trained classes and is not a calibrated probability of disease presence or severity. Nutrient deficiencies, herbicide drift, sunscald, and drought stress can mimic infectious leaf spots; confirm atypical or high-impact cases with a local agronomist or plant diagnostic clinic."),
                    ("2. Symptom Differentiation: Fungal, Bacterial & Viral",
                     "Fungal foliar infections often show concentric rings, fuzzy spore layers, or distinct borders with yellow halos. Bacterial lesions frequently appear water-soaked with greasy margins or angular shapes bounded by small veins. Viral symptoms typically appear systemically on young shoots as mosaic mottling, vein clearing, or leaf curling."),
                ],
                [
                    ("3. Transparent Severity Indicators & Recovery Monitoring",
                     "True field disease severity requires measuring lesion area across multiple leaves and canopy levels in the field. Automated single-leaf severity indicators (Low, Moderate, High) are preliminary screening estimates derived from model confidence and documented pathogen progression profiles. Existing necrotic leaf tissue does not turn green again; evaluate treatment success over 7-14 days by inspecting newly emerging shoots and upper leaves for absence of fresh lesions."),
                ],
            ],
        ),
    ]

    for filename, title, subtitle, pages in docs:
        path = _write_pdf(filename, title, subtitle, pages)
        print(f"Generated {path.name} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
