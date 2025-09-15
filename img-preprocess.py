## Image Preprocessing Techniques

## Resolution and DPI Enhancement:
## • Upscale images to at least 300 DPI before processing
## • Use bicubic interpolation for better quality

## Noise Reduction and Sharpening:
import cv2
import numpy as np
import boto3
import json
from PIL import Image  

def preprocess_image(image_data):
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray)

    # Sharpen
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)

    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(sharpened)

    return enhanced


# Deskewing and Perspective Correction:
def deskew_image(image):
    coords = np.column_stack(np.where(image > 0))
    angle = cv2.minAreaRect(coords)[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    return rotated

def upload_processed_image(s3, bucket, key, image):
    _, buffer = cv2.imencode('.jpg', image)
    s3.put_object(Bucket=bucket, Key=key, Body=buffer.tobytes())

# Multi-Stage Document Processing Pipeline
# 1. Preprocess with Lambda
def lambda_handler(event, context):
    s3 = boto3.client('s3')

    # Download image
    bucket = event['bucket']
    key = event['key']

    # Download and apply preprocessing
    response = s3.get_object(Bucket=bucket, Key=key)
    image_data = response['Body'].read()
    processed_image = preprocess_image(image_data)

    # Upload processed version
    processed_key = f"processed/{key}"
    upload_processed_image(s3, bucket, processed_key, processed_image)

    return {'processed_key': processed_key}

# 2. Enhanced Textract Configuration with Human Review
def extract_with_textract(bucket, key):
    textract = boto3.client('textract')

    response = textract.analyze_document(
        Document={'S3Object': {'Bucket': bucket, 'Name': key}},
        FeatureTypes=['TABLES', 'FORMS'],
        HumanLoopConfig={
            'HumanLoopName': f'review-{key}',
            'FlowDefinitionArn': 'arn:aws:sagemaker:region:account:flow-definition/textract-review',
            'DataAttributes': {
                'ContentClassifiers': ['FreeOfPersonallyIdentifiableInformation']
            }
        }
    )
    return response

# 3. Post-process with Bedrock (python)
def enhance_with_bedrock(extracted_text, document_type):
    bedrock = boto3.client('bedrock-runtime')
    
    prompt = f"""
    Analyze this extracted text and correct any OCR errors, especially missing digits:
    
    Text: {extracted_text}
    Document Type: {document_type}
    
    Focus on:
    - Complete number sequences
    - Standard document formats
    - Context-based corrections
    """
    
    response = bedrock.invoke_model(
        modelId='anthropic.claude-3-sonnet-20240229-v1:0',
        body=json.dumps({
            'anthropic_version': 'bedrock-2023-05-31',
            'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': 1000
        })
    )

    return response

## Additional Improvements
## Document-Specific Preprocessing:
## • For invoices: Enhance table borders and align text
## • For forms: Improve checkbox and field boundary detection
## • For handwritten text: Apply morphological operations

## Quality Assessment
def assess_image_quality(image):
    # Calculate sharpness using Laplacian variance
    laplacian_var = cv2.Laplacian(image, cv2.CV_64F).var()

    # Check contrast
    contrast = image.std()

    return {
        'sharpness': laplacian_var,
        'contrast': contrast,
        'needs_enhancement': laplacian_var < 100 or contrast < 50
    }

