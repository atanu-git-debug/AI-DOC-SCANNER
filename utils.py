import re
import numpy as np

def clean_text(lines):
    """
    Cleans OCR text lines by removing excessive whitespace and joining them.
    
    Args:
        lines: List of text strings from OCR
    
    Returns:
        Cleaned concatenated text string
    """
    if not lines:
        return ""
    
    cleaned = []
    for line in lines:
        # Remove extra whitespace
        line = re.sub(r'\s+', ' ', str(line)).strip()
        if line:
            cleaned.append(line)
    
    return '\n'.join(cleaned)


def average_confidence(confidences):
    """
    Calculate average confidence score from list of confidence values.
    
    Args:
        confidences: List of float confidence scores (0.0-1.0)
    
    Returns:
        Average confidence as float, or 0.0 if empty
    """
    if not confidences:
        return 0.0
    
    return float(np.mean(confidences))


def classify_document(text: str, file_type: str = "") -> str:
    """Dynamically categorizes the document based on academic keywords."""
    text_lower = text.lower()
    
    # 1. Check for Syllabi / Administrative
    if any(keyword in text_lower for keyword in ["syllabus", "course outline", "grading scale", "office hours"]):
        return "syllabus"
        
    # 2. Check for Assignments / Exams
    elif any(keyword in text_lower for keyword in ["assignment", "homework", "due date", "total marks", "exam"]):
        return "assignment_exam"
        
    # 3. Check for Technical / Research Papers
    elif any(keyword in text_lower for keyword in ["abstract", "methodology", "conclusion", "ieee", "arxiv"]):
        return "research_paper"
        
    # 4. Check for Programming / Code Snippets (e.g., C, C++, Bare Metal)
    elif any(keyword in text_lower for keyword in ["#include", "int main", "void", "struct", "pointer"]):
        return "code_snippet"

    # 5. Default Fallback
    return "lecture_notes"

def extract_course_code(text: str):
    """Uses Regex to find standard course codes (e.g., CS101, MTH-205, GATE-DA)."""
    # Looks for 2-4 letters, optional space/dash, followed by 2-4 numbers/letters
    match = re.search(r'[A-Z]{2,4}[\s-]?[A-Z0-9]{2,4}', text)
    return match.group(0) if match else "Unknown Course"

def extract_topic(text: str):
    """Pulls the first substantive line as a topic title."""
    lines = [line.strip() for line in text.split('\n') if len(line.strip()) > 5]
    return lines[0] if lines else "General Notes"

def generate_dynamic_identity(frontend_profile: dict) -> str:
    """
    Builds a synthetic profile using Frontend Auth data + (Optional) Graph Context.
    This injects high-quality context into Identity Documents when OCR is unreliable.
    """

    name = frontend_profile.get('name', 'Unknown User')
    email = frontend_profile.get('email', 'No email provided')
    role = frontend_profile.get('role', 'student')

    profile_text = f"Identity Verified: {name}. Contact: {email}. System Role: {role}. "

    if "major" in frontend_profile:
        profile_text += f"Major: {frontend_profile['major']}. "
        
    if "graduation_year" in frontend_profile:
        profile_text += f"Expected Graduation: {frontend_profile['graduation_year']}. "

    return profile_text