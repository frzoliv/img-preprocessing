# Image Preprocessing Pipeline

A comprehensive image preprocessing solution for document analysis using AWS services and OpenCV.

## Overview

This pipeline enhances document images for better OCR accuracy using advanced preprocessing techniques, AWS Lambda, Amazon Textract, and Amazon Bedrock.

## Features

- **Image Enhancement**: Noise reduction, sharpening, and contrast enhancement
- **Deskewing**: Automatic rotation correction for skewed documents
- **Quality Assessment**: Automated image quality evaluation
- **AWS Integration**: Seamless processing with S3, Lambda, Textract, and Bedrock
- **Multi-stage Pipeline**: Preprocessing → OCR → AI-powered text correction

## Requirements

```
opencv-python
numpy
boto3
Pillow
```

## Core Functions

### `preprocess_image(image_data)`
Applies comprehensive image enhancement:
- Converts to grayscale
- Denoises using Non-local Means
- Sharpens with custom kernel
- Enhances contrast with CLAHE

### `deskew_image(image)`
Corrects document rotation using minimum area rectangle detection.

### `assess_image_quality(image)`
Evaluates image sharpness and contrast to determine if enhancement is needed.

### `lambda_handler(event, context)`
AWS Lambda function for automated S3-triggered preprocessing.

### `extract_with_textract(bucket, key)`
Configures Amazon Textract with human review loop for complex documents.

### `enhance_with_bedrock(extracted_text, document_type)`
Uses Amazon Bedrock to correct OCR errors and improve text accuracy.

## Usage

### Local Processing
```python
from img_preprocess import preprocess_image, assess_image_quality

# Load and preprocess image
with open('document.jpg', 'rb') as f:
    image_data = f.read()

processed_image = preprocess_image(image_data)
quality_metrics = assess_image_quality(processed_image)
```

### AWS Lambda Deployment
Deploy as Lambda function with S3 trigger for automatic document processing.

## Document-Specific Optimizations

- **Invoices**: Enhanced table border detection and text alignment
- **Forms**: Improved checkbox and field boundary recognition  
- **Handwritten Text**: Morphological operations for better character separation

## Quality Thresholds

- **Sharpness**: Laplacian variance > 100
- **Contrast**: Standard deviation > 50
- Images below thresholds trigger automatic enhancement

## AWS Services Integration

- **S3**: Document storage and retrieval
- **Lambda**: Serverless preprocessing execution
- **Textract**: OCR with human review capabilities
- **Bedrock**: AI-powered text correction and enhancement