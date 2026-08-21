from docx import Document
from docx.shared import Inches

def create_word_document():
    # Create a new Document
    doc = Document()

    # Title
    doc.add_heading('Biometric Model Evaluation Report', 0)

    # 1. Executive Summary
    doc.add_heading('1. Executive Summary', level=2)
    doc.add_paragraph(
        "This report provides a comparative analysis of four biometric authentication models: "
        "two facial recognition models (PyTorch and TensorFlow), a Palm Print model, and a Palm Vein model. "
        "The models were evaluated based on their Verification Accuracy and the Area Under the Curve (AUC) "
        "to determine their effectiveness, reliability, and security potential."
    )

    # 2. Performance Summary Table
    doc.add_heading('2. Performance Summary Table', level=2)
    
    # Data for the table
    table_data = [
        ("Biometric Model", "Verification Accuracy", "Area Under the Curve (AUC)", "Corresponding Report Image"),
        ("PyTorch Face Model", "94.23%", "0.9776", "Pytorch_face_report_2.png"),
        ("TensorFlow Face Model", "91.74%", "0.9466", "biometric_evaluation_report_2.png"),
        ("Palm Print Model", "89.61%", "0.9686", "Palmprint_Report_Results_2.png"),
        ("Palm Vein Model", "88.48%", "0.9578", "Palmvein_model_results_2.png")
    ]

    # Create the table in Word
    table = doc.add_table(rows=1, cols=4)
    table.style = 'Table Grid'
    
    # Add Header Row
    hdr_cells = table.rows[0].cells
    for i, heading in enumerate(table_data[0]):
        hdr_cells[i].text = heading
        
    # Add Data Rows
    for row in table_data[1:]:
        row_cells = table.add_row().cells
        for i, cell_data in enumerate(row):
            row_cells[i].text = cell_data

    # 3. Explanation of Evaluation Metrics
    doc.add_heading('3. Explanation of Evaluation Metrics', level=2)
    doc.add_paragraph("To fully understand the performance of these models, it is important to define the core metrics used for evaluation:")
    doc.add_paragraph("Verification Accuracy: This percentage represents the rate at which the model correctly verifies a user's identity (correctly accepting true matches and correctly rejecting false matches). A higher percentage indicates a more accurate system.", style='List Bullet')
    doc.add_paragraph("Area Under the Curve (AUC): This metric measures the model's ability to distinguish between genuine users and imposters across all possible classification thresholds. An AUC score ranges from 0 to 1, where 1.0 represents a perfect model that makes zero mistakes. An AUC closer to 1.0 indicates a highly robust model that can consistently separate true identities from false ones.", style='List Bullet')

    # 4. Model-by-Model Analysis
    doc.add_heading('4. Model-by-Model Analysis', level=2)
    
    # PyTorch
    doc.add_heading('PyTorch Face Model', level=3)
    doc.add_paragraph("Performance: 94.23% Accuracy | 0.9776 AUC", style='List Bullet')
    doc.add_paragraph("Explanation: This model is the highest-performing system in the evaluation. With an accuracy of over 94% and an AUC nearing a perfect 1.0, it demonstrates exceptional capability in distinguishing genuine users from imposters. This model is best suited for primary authentication in high-security environments.", style='List Bullet')

    # TensorFlow
    doc.add_heading('TensorFlow Face Model', level=3)
    doc.add_paragraph("Performance: 91.74% Accuracy | 0.9466 AUC", style='List Bullet')
    doc.add_paragraph("Explanation: While performing well, the TensorFlow model trails behind the PyTorch implementation in both raw accuracy and AUC. It is a capable model for standard verification tasks but will produce a slightly higher rate of false acceptances or false rejections compared to its PyTorch counterpart.", style='List Bullet')

    # Palm Print
    doc.add_heading('Palm Print Model', level=3)
    doc.add_paragraph("Performance: 89.61% Accuracy | 0.9686 AUC", style='List Bullet')
    doc.add_paragraph("Explanation: Palm print verification offers a strong alternative to facial recognition. Though its raw accuracy (89.61%) is lower than the facial models, its high AUC (0.9686) is notable. This high AUC indicates that the model is highly stable and that its threshold can be tuned to highly prioritize security (minimizing false accepts) without drastically failing.", style='List Bullet')

    # Palm Vein
    doc.add_heading('Palm Vein Model', level=3)
    doc.add_paragraph("Performance: 88.48% Accuracy | 0.9578 AUC", style='List Bullet')
    doc.add_paragraph("Explanation: The Palm Vein model has the lowest verification accuracy of the group at 88.48%. However, an AUC of 0.9578 still demonstrates excellent discriminative power. Because palm vein patterns are internal to the body, this biometric modality is highly resistant to spoofing (e.g., using a photo or mask to trick the system). Therefore, despite the slightly lower accuracy, it remains an incredibly secure option for physical access control.", style='List Bullet')

    # 5. Conclusion
    doc.add_heading('5. Conclusion', level=2)
    doc.add_paragraph(
        "The PyTorch Face Model is the recommended choice for applications requiring the highest raw accuracy and overall reliability. "
        "However, for multi-factor authentication or systems requiring extreme anti-spoofing measures, integrating the Palm Print "
        "or Palm Vein models would provide highly robust security due to their excellent AUC scores and unique physiological markers."
    )

    # Save the document
    file_name = "Biometric_Evaluation_Report.docx"
    doc.save(file_name)
    print(f"Success! The word document has been saved as '{file_name}' in your current directory.")

if __name__ == "__main__":
    create_word_document()