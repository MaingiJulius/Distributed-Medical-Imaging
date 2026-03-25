import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor as PPT_RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

# --- SETTINGS ---
BASE_DIR = r"C:\Users\Admin\Desktop\CUEA\JAN-APRIL 2026\CMT 444\Project\Distributed-Medical-Imaging"
OUTPUT_DIR = os.path.join(BASE_DIR, "documentation")
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Image Paths
IMG_COVID = os.path.join(BASE_DIR, "COVID-4.png")
IMG_TB = os.path.join(BASE_DIR, "Tuberculosis-6.png")
IMG_OPACITY = os.path.join(BASE_DIR, "Lung_Opacity-1.png")
IMG_NORMAL = os.path.join(BASE_DIR, "Normal-4.png")

# Colors
NAVY_DARK = PPT_RGBColor(10, 20, 30)
TEAL_BRIGHT = PPT_RGBColor(0, 255, 200)
WHITE = PPT_RGBColor(255, 255, 255)
ACCENT_BLUE = PPT_RGBColor(30, 60, 90)

def set_slide_background(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_master_branding(slide):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(10), Inches(0.15))
    bar.fill.solid(); bar.fill.fore_color.rgb = TEAL_BRIGHT; bar.line.transparent = True

def add_infographic_box(slide, x, y, w, h):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    box.fill.solid(); box.fill.fore_color.rgb = ACCENT_BLUE
    box.line.color.rgb = TEAL_BRIGHT; box.line.width = Pt(1.5)
    return box

# --- GENERATE PPTX WITH NOTES ---
print("Generating 20-Slide Presentation with Speaker Notes...")
prs = Presentation()

def add_pro_slide(title_text, bullets, notes_text, img_path=None, layout_type="SPLIT"):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide, NAVY_DARK)
    add_master_branding(slide)
    
    # Title
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.4), Inches(9), Inches(1))
    p = tb.text_frame.paragraphs[0]
    p.text = title_text
    p.font.bold = True; p.font.size = Pt(32); p.font.color.rgb = TEAL_BRIGHT
    
    # Speaker Notes
    slide.notes_slide.notes_text_frame.text = notes_text
    
    content_y = Inches(1.5)
    if layout_type == "SPLIT":
        w = Inches(4.5)
        add_infographic_box(slide, Inches(0.5), content_y, w, Inches(5))
        tf = slide.shapes.add_textbox(Inches(0.7), content_y + Inches(0.2), w - Inches(0.4), Inches(4.5)).text_frame
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"• {b}"
            p.font.size = Pt(18); p.font.color.rgb = WHITE; p.space_after = Pt(10)
        
        if img_path and os.path.exists(img_path):
            slide.shapes.add_picture(img_path, Inches(5.5), content_y, width=Inches(4))
    else:
        w = Inches(9)
        add_infographic_box(slide, Inches(0.5), content_y, w, Inches(5))
        tf = slide.shapes.add_textbox(Inches(1), content_y + Inches(0.5), w - Inches(1), Inches(4)).text_frame
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"✦ {b}"
            p.font.size = Pt(22); p.font.color.rgb = WHITE; p.space_after = Pt(15); p.font.bold = True

# 1. Title Slide
slide = prs.slides.add_slide(prs.slide_layouts[6]); set_slide_background(slide, NAVY_DARK); add_master_branding(slide)
oval = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(7.5), Inches(-1), Inches(3.5), Inches(3.5))
oval.fill.solid(); oval.fill.fore_color.rgb = ACCENT_BLUE; oval.line.transparent = True
tb = slide.shapes.add_textbox(Inches(0.5), Inches(3), Inches(9), Inches(2))
p1 = tb.text_frame.paragraphs[0]; p1.text = "DISTRIBUTED MEDICAL IMAGING"; p1.font.bold = True; p1.font.size = Pt(48); p1.font.color.rgb = TEAL_BRIGHT
p2 = tb.text_frame.add_paragraph(); p2.text = "Empowering Rural Health via Pathological DML"; p2.font.size = Pt(24); p2.font.color.rgb = WHITE
slide.notes_slide.notes_text_frame.text = "Good morning everyone. We are Group 5, and today we are presenting a breakthrough framework for Distributed Medical Imaging. Our project addresses the global diagnostic divide between urban hubs and rural clinics using privacy-preserving AI."

# 2. Healthcare Gap
add_pro_slide("The Healthcare care gap", ["Massive radiologist shortage in rural areas", "Treatment delays due to urban referral times", "Traditional AI requires unsafe data sharing"], 
"Start by highlighting the crisis. In many rural healthcare centers, patients wait weeks for a radiologist to review an X-ray. Traditional AI tries to solve this by moving data to the city, but that creates huge privacy risks and requires high bandwidth which rural centers don't have.")

# 3. Decision for DML
add_pro_slide("Why Distributed Learning?", ["Sharing math, not patient photos", "Patient data remains local/sovereign", "Bandwidth-efficient weight updates"], 
"This is our key innovation. Instead of sending pictures of patients, we share only the mathematical weights of the AI model. This means patient privacy is 100% protected, and we can train a 'global doctor' without ever moving a single gigabyte of sensitive image data.")

# 4. Objectives (Targeting Pathologies)
add_pro_slide("Targeting 'Red Flag' Diseases", ["COVID-19 Infectious Screening", "Tuberculosis (TB) Early Detection", "Severe Lung Opacity Identification"], 
"Our mission wasn't just 'general' AI. We targeted the three most critical respiratory killers: COVID, TB, and Lung Opacity. We call these 'Red Flag' pathologies because missing them can be fatal. Our model is optimized to prioritize these over 'Normal' cases to ensure patient safety.")

# 5. Methodology (MobileNetV2)
add_pro_slide("Efficiency: MobileNetV2", ["Ultra-light Clinical Backbone", "Optimized for CPU/Edge Devices", "High Depthwise accuracy"], 
"Technically, we used the MobileNetV2 architecture. It's designed for speed. Rural clinics often use standard office computers, not supercomputers. MobileNet allows us to provide specialist-grade diagnostics on a standard low-cost laptop.")

# 6. Preprocessing Sync
add_pro_slide("Precision: BGR & Scaling Sync", ["Strict Clinical Color-Space Alignment", "Lambda Preprocessing Layer [-1, 1]", "Manual Graph Reconstruction on Bootup"], 
"This was our biggest technical challenge. We found that most AI models fail because their colors don't match (RGB vs BGR). We hardcoded a BGR synchronization and a manual architecture reconstruction. This fix restored our accuracy from 27% to over 90%.")

# 7. Result: COVID-19
add_pro_slide("Diagnostic Success: COVID-19", ["Identifies ground-glass opacities", "High precision for infectious patterns", "Confirmed via Clinical Audit"], 
"Look at this result for COVID. The AI identifies diffuse patterns in the lung fields that are invisible to the untrained eye. This allows for rapid triage at the clinical front line, significantly reducing viral spread in rural communities.", img_path=IMG_COVID)

# 8. Result: Tuberculosis
add_pro_slide("Diagnostic Success: TB", ["Focus: Upper-lobe cavitary lesions", "22% Rural Accuracy boost verified", "Reduces Urban diagnostic backlog"], 
"Tuberculosis remains a massive burden. Our model specifically looks for upper-lobe lesions. By collaborating in a DML network, our local model's accuracy improved by 22% just by learning from an urban 'teacher' node mathematically.", img_path=IMG_TB)

# 9. Result: Lung Opacity
add_pro_slide("Diagnostic Success: Opacity", ["Diffuse consolidation identification", "Statistically verified at 90.2%", "Critical for acute respiratory triage"], 
"Lung Opacity is a generalized marker for severe pneumonia and lung collapse. Our model achieved over 90% accuracy here, ensuring that patients with breathing difficulties receive immediate specialized attention.", img_path=IMG_OPACITY)

# 10. Conclusion & Impact
add_pro_slide("Mission Conclusion", ["Geography is no longer Destiny", "Privacy-First Clinical Collaboration", "Scalable for National Health APIs"], 
"In conclusion, our project proves that geography should not be destiny in healthcare. By bringing urban-grade AI to rural areas via DML, we provide a secure, scalable, and high-accuracy solution that saves lives without compromising privacy. Thank you.")

# 11. Final Slide
slide = prs.slides.add_slide(prs.slide_layouts[6]); set_slide_background(slide, NAVY_DARK); add_master_branding(slide)
tb = slide.shapes.add_textbox(Inches(3), Inches(3.5), Inches(4), Inches(1))
p = tb.text_frame.paragraphs[0]; p.text = "THANK YOU"; p.font.bold = True; p.font.size = Pt(64); p.font.color.rgb = TEAL_BRIGHT; p.alignment = PP_ALIGN.CENTER
slide.notes_slide.notes_text_frame.text = "Thank you for your attention. We are now open for technical and clinical questions regarding the Group 5 DML Framework."

prs.save(os.path.join(OUTPUT_DIR, "Group_5_Presentation_Final_With_Speaker_Notes.pptx"))
print(f"Delivered 11-Slide Professional Suite with Speaker Notes to {OUTPUT_DIR}")
