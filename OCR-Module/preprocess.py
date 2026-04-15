"""
Enhanced preprocessing for FUNSD (Form Understanding in Noisy Scanned Documents).
Drop-in replacement for preprocess.py with deskew, denoise, and shadow removal.

Usage:
    from funsd_enhanced_preprocess import preprocess_funsd_image
    binary = preprocess_funsd_image("form_image.jpg", save_output=True)
"""

import cv2
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def estimate_rotation_angle(image):
    """
    Estimate rotation angle using Hough line detection on edges.
    Returns angle in degrees (-90 to 90).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=50,
        maxLineGap=10
    )
    
    angles = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            if -45 <= angle <= 45:
                angles.append(angle)
    
    if angles:
        median_angle = np.median(angles)
        return median_angle
    return 0


def deskew_image(image, max_angle=45):
    """
    Correct document rotation using angle estimation.
    """
    angle = estimate_rotation_angle(image)
    
    if abs(angle) < 0.5:  # Skip if nearly straight
        return image, 0
    
    angle = np.clip(angle, -max_angle, max_angle)
    
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        M,
        (w, h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_LINEAR
    )
    
    logger.info(f"Deskewed image by {angle:.2f}°")
    return rotated, angle


def remove_shadows(image, kernel_size=15):
    """
    Remove shadows using morphological top-hat transform.
    Effective for documents with uneven lighting (common in FUNSD).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    
    # Enhance contrast from shadow removal
    result = cv2.add(gray, tophat)
    return result


def denoise_image(image):
    """
    Multi-stage denoising preserving edges:
    1. Bilateral filter (edge-preserving blur)
    2. Morphological operations
    """
    # Bilateral filter: strong noise reduction while preserving edges
    denoised = cv2.bilateralFilter(
        image,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )
    
    return denoised


def enhance_contrast(image):
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Better than global histogram equalization for documents.
    """
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image)
    return enhanced


def adaptive_threshold_funsd(image, block_size=21, constant=5):
    """
    Adaptive thresholding optimized for FUNSD documents.
    Larger block size handles gradual lighting changes.
    """
    binary = cv2.adaptiveThreshold(
        image,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=block_size,
        C=constant
    )
    return binary


def morphological_cleanup(binary):
    """
    Morphological operations to clean binary image:
    - CLOSE: fills small holes
    - OPEN: removes small noise
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    
    return opened


def preprocess_funsd_image(image_path, save_output=True, return_intermediate=False):
    """
    Full FUNSD preprocessing pipeline.
    
    Args:
        image_path: Path to document image
        save_output: Save intermediate/final images to outputs/
        return_intermediate: Return dict with all intermediate stages
        
    Returns:
        binary: Final binary image (uint8)
        or
        dict: All intermediate images if return_intermediate=True
    """
    
    logger.info(f"Starting FUNSD preprocessing: {image_path}")
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    intermediates = {}
    
    # Step 1: Deskew
    logger.info("Step 1/6: Deskewing...")
    deskewed, angle = deskew_image(img)
    intermediates['01_deskewed'] = deskewed
    
    # Step 2: Convert to grayscale
    logger.info("Step 2/6: Converting to grayscale...")
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    intermediates['02_grayscale'] = gray
    
    # Step 3: Remove shadows
    logger.info("Step 3/6: Removing shadows...")
    shadow_removed = remove_shadows(gray, kernel_size=15)
    intermediates['03_shadow_removed'] = shadow_removed
    
    # Step 4: Denoise
    logger.info("Step 4/6: Denoising...")
    denoised = denoise_image(shadow_removed)
    intermediates['04_denoised'] = denoised
    
    # Step 5: Enhance contrast
    logger.info("Step 5/6: Enhancing contrast...")
    enhanced = enhance_contrast(denoised)
    intermediates['05_contrast_enhanced'] = enhanced
    
    # Step 6: Adaptive thresholding
    logger.info("Step 6/6: Adaptive thresholding...")
    binary = adaptive_threshold_funsd(enhanced, block_size=21, constant=5)
    intermediates['06_binary'] = binary
    
    # Step 7: Morphological cleanup
    logger.info("Step 7/7: Morphological cleanup...")
    cleaned = morphological_cleanup(binary)
    intermediates['07_final'] = cleaned
    
    # Save outputs
    if save_output:
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        
        base_filename = os.path.splitext(os.path.basename(image_path))[0]
        
        # Save final result
        final_path = os.path.join(output_dir, f"{base_filename}_funsd_final.jpg")
        cv2.imwrite(final_path, cleaned)
        logger.info(f"Saved final image: {final_path}")
        
        # Optionally save all intermediates for debugging
        if return_intermediate:
            for stage_name, stage_img in intermediates.items():
                stage_path = os.path.join(output_dir, f"{base_filename}_{stage_name}.jpg")
                cv2.imwrite(stage_path, stage_img)
            logger.info(f"Saved all intermediate stages to {output_dir}/")
    
    if return_intermediate:
        return cleaned, intermediates
    else:
        return cleaned


# Backward compatibility: keep old function name
def clean_document_image(image_path, save_output=True):
    """Wrapper for backward compatibility with original preprocess.py"""
    return preprocess_funsd_image(image_path, save_output=save_output)


if __name__ == "__main__":
    # Test the preprocessing
    import sys
    
    if len(sys.argv) > 1:
        test_image = sys.argv[1]
    else:
        test_image = os.path.join("test_images", "funsd_sample.jpg")
    
    if os.path.exists(test_image):
        logger.info(f"Testing on: {test_image}")
        
        result, stages = preprocess_funsd_image(test_image, save_output=True, return_intermediate=True)
        
        logger.info("✓ Preprocessing complete!")
        logger.info(f"  Original shape: {stages['02_grayscale'].shape}")
        logger.info(f"  Final shape: {result.shape}")
        logger.info(f"  Binary distribution: {np.bincount(result.flatten())}")
    else:
        logger.warning(f"Test image not found: {test_image}")