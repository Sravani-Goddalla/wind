import os
import json
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from pathlib import Path

class AdvancedCombinedWindTurbineInference:
    """
    Advanced Combined Wind Turbine Inference System
    
    This system combines:
    1. Image slicing anomaly detection (using your existing system)
    2. Component detection (for turbine parts)
    3. Smart association between anomalies and components
    """
    
    def __init__(self, 
                 components_model_path="wind_turbine_parts/best_components.pt",
                 anomaly_model_path="best_data_patch.pt",
                 slice_size=1024):
        """
        Initialize the advanced combined inference system
        
        Args:
            components_model_path: Path to components detection model
            anomaly_model_path: Path to anomaly detection model (patch-based)
            slice_size: Size for image slicing (default 1024)
        """
        self.components_model_path = components_model_path
        self.anomaly_model_path = anomaly_model_path
        self.slice_size = slice_size
        
        # Load models
        print("Loading components model...")
        self.components_model = YOLO(components_model_path)
        print("Loading anomaly model...")
        self.anomaly_model = YOLO(anomaly_model_path)
        
        # Expected classes
        self.component_classes = ["blade", "tower", "hub", "nacelle"]
        self.anomaly_classes = ["crack", "damage", "erosion", "corrosion", "shoe mark"]
        
        # Verify anomaly model classes
        model_classes = list(self.anomaly_model.names.values())
        print(f"Anomaly model classes: {model_classes}")
        if model_classes != self.anomaly_classes:
            print(f"WARNING: Anomaly model classes don't match expected order!")
            print(f"Expected: {self.anomaly_classes}")
            print(f"Got:      {model_classes}")
        else:
            print("✓ Anomaly model classes match expected order")
        
        print("Models loaded successfully!")
        
    def slice_image(self, image: np.ndarray) -> List[Dict]:
        """
        Slice image into patches (using your existing logic)
        """
        height, width = image.shape[:2]
        slices = []
        slice_id = 0
        
        # Calculate number of slices needed
        rows = (height + self.slice_size - 1) // self.slice_size
        cols = (width + self.slice_size - 1) // self.slice_size
        
        print(f"Image dimensions: {width}x{height}")
        print(f"Will create {rows}x{cols} = {rows*cols} slices")
        
        for row in range(rows):
            for col in range(cols):
                # Calculate slice boundaries
                y_start = row * self.slice_size
                x_start = col * self.slice_size
                y_end = min(y_start + self.slice_size, height)
                x_end = min(x_start + self.slice_size, width)
                
                # Extract slice
                slice_img = image[y_start:y_end, x_start:x_end]
                
                # Pad slice if it's smaller than slice_size
                if slice_img.shape[0] < self.slice_size or slice_img.shape[1] < self.slice_size:
                    padded_slice = np.zeros((self.slice_size, self.slice_size, 3), dtype=np.uint8)
                    padded_slice[:slice_img.shape[0], :slice_img.shape[1]] = slice_img
                    slice_img = padded_slice
                
                slices.append({
                    'id': slice_id,
                    'image': slice_img,
                    'x_offset': x_start,
                    'y_offset': y_start,
                    'original_width': x_end - x_start,
                    'original_height': y_end - y_start,
                    'row': row,
                    'col': col
                })
                
                slice_id += 1
        
        return slices
    
    def calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate Intersection over Union (IoU) of two bounding boxes
        """
        # Calculate intersection coordinates
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        # Calculate intersection area
        if x2_inter <= x1_inter or y2_inter <= y1_inter:
            return 0.0
        
        intersection_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        # Calculate union area
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - intersection_area
        
        if union_area == 0:
            return 0.0
        
        return intersection_area / union_area
    
    def apply_nms(self, detections: List[Dict], iou_threshold: float = 0.4) -> List[Dict]:
        """
        Apply Non-Maximum Suppression (using your existing logic)
        """
        if len(detections) == 0:
            return []
        
        # Group detections by class
        class_groups = {}
        for det in detections:
            class_name = det['class']
            if class_name not in class_groups:
                class_groups[class_name] = []
            class_groups[class_name].append(det)
        
        # Apply NMS to each class separately
        final_detections = []
        for class_name, class_detections in class_groups.items():
            # Sort by confidence (highest first)
            class_detections.sort(key=lambda x: x['confidence'], reverse=True)
            
            # Apply NMS
            keep = []
            while class_detections:
                # Take the detection with highest confidence
                current = class_detections.pop(0)
                keep.append(current)
                
                # Remove detections that have high IoU with current detection
                remaining = []
                for det in class_detections:
                    iou = self.calculate_iou(current['bbox'], det['bbox'])
                    if iou <= iou_threshold:  # Keep if IoU is low
                        remaining.append(det)
                
                class_detections = remaining
            
            final_detections.extend(keep)
        
        return final_detections
    
    def detect_components(self, image: np.ndarray, conf_threshold: float = 0.5) -> List[Dict]:
        """
        Detect wind turbine components in the full image
        """
        results = self.components_model(image, conf=conf_threshold, verbose=False)
        
        component_detections = []
        if results and len(results) > 0:
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    classes = result.boxes.cls.cpu().numpy()
                    
                    for box, conf, cls in zip(boxes, confidences, classes):
                        class_name = self.components_model.names[int(cls)]
                        component_detections.append({
                            'class': class_name,
                            'confidence': round(float(conf), 3),
                            'bbox': [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                        })
        
        return component_detections
    
    def detect_anomalies_with_slicing(self, image: np.ndarray, conf_threshold: float = 0.25, 
                                    iou_threshold: float = 0.4, save_slices: bool = False,
                                    image_name: str = "", output_dir: str = None) -> List[Dict]:
        """
        Detect anomalies using image slicing (your existing approach)
        """
        # Slice the image
        slices = self.slice_image(image)
        
        # Process each slice
        slice_detections = []
        for i, slice_data in enumerate(slices):
            print(f"Processing slice {i+1}/{len(slices)} (Row: {slice_data['row']}, Col: {slice_data['col']})")
            
            # Run inference on slice
            results = self.anomaly_model(slice_data['image'], conf=conf_threshold, verbose=False)
            
            detections = []
            if results and len(results) > 0:
                for result in results:
                    if result.boxes is not None and len(result.boxes) > 0:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy()
                        classes = result.boxes.cls.cpu().numpy()
                        
                        for box, conf, cls in zip(boxes, confidences, classes):
                            class_name = self.anomaly_model.names[int(cls)]
                            detections.append({
                                'class': class_name,
                                'confidence': round(float(conf), 2),  # Match working version (2 decimals)
                                'bbox': [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
                            })
            
            slice_detections.append({
                'x_offset': slice_data['x_offset'],
                'y_offset': slice_data['y_offset'],
                'detections': detections,
                'slice_data': slice_data
            })
            
            # Print detection count like in working version
            if detections:
                print(f"  Found {len(detections)} detections in slice")
            
            # Save slice if requested (regardless of detections)
            if save_slices and output_dir:
                self.save_slice(slice_data, detections, image_name, i, output_dir)
        
        # Merge detections from all slices
        merged_detections = self.merge_slice_detections(slice_detections, image.shape[:2], iou_threshold)
        
        return merged_detections
    
    def merge_slice_detections(self, slice_detections: List[Dict], image_shape: Tuple[int, int], 
                             iou_threshold: float = 0.4) -> List[Dict]:
        """
        Merge detections from all slices back to original image coordinates
        """
        all_detections = []
        
        for slice_data in slice_detections:
            x_offset = slice_data['x_offset']
            y_offset = slice_data['y_offset']
            
            for detection in slice_data['detections']:
                # Convert slice coordinates back to original image coordinates
                bbox = detection['bbox']
                original_bbox = [
                    bbox[0] + x_offset,  # x1
                    bbox[1] + y_offset,  # y1
                    bbox[2] + x_offset,  # x2
                    bbox[3] + y_offset   # y2
                ]
                
                # Ensure bbox is within image boundaries
                original_bbox[0] = max(0, min(original_bbox[0], image_shape[1]))
                original_bbox[1] = max(0, min(original_bbox[1], image_shape[0]))
                original_bbox[2] = max(0, min(original_bbox[2], image_shape[1]))
                original_bbox[3] = max(0, min(original_bbox[3], image_shape[0]))
                
                # Only add detection if bbox is valid
                if original_bbox[2] > original_bbox[0] and original_bbox[3] > original_bbox[1]:
                    all_detections.append({
                        'class': detection['class'],
                        'confidence': detection['confidence'],
                        'bbox': original_bbox
                    })
        
        # Apply Non-Maximum Suppression
        return self.apply_nms(all_detections, iou_threshold)
    
    def associate_anomalies_with_components(self, component_detections: List[Dict], 
                                          anomaly_detections: List[Dict], 
                                          association_threshold: float = 0.1) -> List[Dict]:
        """
        Intelligent association of anomalies with components:
        1. If anomaly is completely inside a component → assign to that component
        2. If anomaly is at boundary → assign to component with maximum overlap
        3. If no overlap → assign to nearest component
        """
        associations = []
        
        for anomaly in anomaly_detections:
            anomaly_bbox = anomaly['bbox']
            best_match = None
            best_score = 0.0
            association_method = "unassociated"
            
            # Step 1: Check if anomaly is completely inside any component
            for component in component_detections:
                if self.is_completely_inside(anomaly_bbox, component['bbox']):
                    best_match = component
                    best_score = 1.0  # Perfect score for complete containment
                    association_method = "inside"
                    break
            
            # Step 2: If not completely inside, find component with maximum overlap
            if not best_match:
                max_iou = 0.0
                for component in component_detections:
                    iou = self.calculate_iou(anomaly_bbox, component['bbox'])
                    if iou > max_iou:
                        max_iou = iou
                        best_match = component
                        best_score = iou
                        association_method = "overlap" if iou > 0 else "unassociated"
            
            # Step 3: If no overlap, find nearest component
            if not best_match or best_score == 0.0:
                min_distance = float('inf')
                nearest_component = None
                
                for component in component_detections:
                    distance = self.calculate_distance_between_boxes(anomaly_bbox, component['bbox'])
                    if distance < min_distance:
                        min_distance = distance
                        nearest_component = component
                
                if nearest_component:
                    best_match = nearest_component
                    best_score = 1.0 / (1.0 + min_distance / 100)  # Distance-based score
                    association_method = "nearest"
            
            # Create association
            association = {
                'anomaly': anomaly,
                'component': best_match,
                'score': round(best_score, 3),
                'method': association_method,
                'status': 'associated' if best_match else 'unassociated'
            }
            associations.append(association)
        
        return associations
    
    def is_completely_inside(self, inner_box: List[float], outer_box: List[float]) -> bool:
        """
        Check if inner_box is completely inside outer_box
        
        Args:
            inner_box: [x1, y1, x2, y2] of the inner box (anomaly)
            outer_box: [x1, y1, x2, y2] of the outer box (component)
        
        Returns:
            True if inner_box is completely inside outer_box
        """
        return (inner_box[0] >= outer_box[0] and  # left edge
                inner_box[1] >= outer_box[1] and  # top edge
                inner_box[2] <= outer_box[2] and  # right edge
                inner_box[3] <= outer_box[3])     # bottom edge
    
    def calculate_distance_between_boxes(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate minimum distance between two bounding boxes
        
        Args:
            box1, box2: Bounding boxes in format [x1, y1, x2, y2]
        
        Returns:
            Minimum distance between the boxes (0 if they overlap)
        """
        # Get centers of both boxes
        center1_x = (box1[0] + box1[2]) / 2
        center1_y = (box1[1] + box1[3]) / 2
        center2_x = (box2[0] + box2[2]) / 2
        center2_y = (box2[1] + box2[3]) / 2
        
        # Calculate distance between centers
        distance = ((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2) ** 0.5
        
        return distance
    
    def save_slice(self, slice_data: Dict, detections: List[Dict], 
                   original_image_name: str, slice_index: int, output_dir: str):
        """
        Save a slice image with or without detections
        Saves ALL slices regardless of whether they contain detections
        """
        # Create slices directory
        image_name_without_ext = os.path.splitext(original_image_name)[0]
        slices_dir = os.path.join(output_dir, f"{image_name_without_ext}_slices")
        os.makedirs(slices_dir, exist_ok=True)
        
        # Get the slice image
        slice_img = slice_data['image'].copy()
        
        # Define colors for different anomaly types
        colors = {
            'crack': (0, 0, 255),        # Red
            'damage': (255, 0, 0),       # Blue
            'erosion': (0, 165, 255),    # Orange
            'corrosion': (128, 0, 128),  # Purple
            'shoe mark': (0, 255, 255),  # Yellow
            'default': (0, 255, 0)       # Green
        }
        
        # Draw detections on the slice (if any)
        if detections:
            for detection in detections:
                bbox = detection['bbox']
                class_name = detection['class']
                confidence = detection['confidence']
                
                # Get coordinates (these are in slice coordinates)
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                
                # Get color for this class
                color = colors.get(class_name, colors['default'])
                
                # Draw bounding box
                cv2.rectangle(slice_img, (x1, y1), (x2, y2), color, 2)
                
                # Prepare label text
                label = f"{class_name}: {confidence:.2f}"
                cv2.putText(slice_img, label, (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Create filename based on whether detections were found
        if detections:
            detection_count = len(detections)
            slice_filename = f"slice_{slice_index:03d}_row{slice_data['row']}_col{slice_data['col']}_detections_{detection_count}.jpg"
        else:
            slice_filename = f"slice_{slice_index:03d}_row{slice_data['row']}_col{slice_data['col']}_no_detections.jpg"
        
        slice_output_path = os.path.join(slices_dir, slice_filename)
        
        # Save the slice image
        success = cv2.imwrite(slice_output_path, slice_img)
        if success:
            if detections:
                detection_summary = ", ".join([f"{d['class']}:{d['confidence']:.2f}" for d in detections])
                print(f"    Saved slice with detections: {slice_filename} [{detection_summary}]")
            else:
                print(f"    Saved slice (no detections): {slice_filename}")
        else:
            print(f"    Failed to save slice: {slice_filename}")
    
    def process_single_image(self, image_path: str, 
                           components_conf: float = 0.5,
                           anomaly_conf: float = 0.25,
                           iou_threshold: float = 0.4,
                           association_threshold: float = 0.1,
                           save_slices: bool = True,
                           output_dir: str = None) -> Dict:
        """
        Process a single image with both models using advanced slicing
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image_name = os.path.basename(image_path)
        print(f"Processing image: {image_name}")
        
        # 1. Detect components in full image
        print("  Detecting components...")
        component_detections = self.detect_components(image, components_conf)
        print(f"  Found {len(component_detections)} components")
        
        # 2. Detect anomalies using slicing
        print("  Detecting anomalies with slicing...")
        anomaly_detections = self.detect_anomalies_with_slicing(
            image, anomaly_conf, iou_threshold, save_slices, image_name, output_dir
        )
        print(f"  Found {len(anomaly_detections)} anomalies after merging")
        
        # 3. Associate anomalies with components
        print("  Associating anomalies with components...")
        associations = self.associate_anomalies_with_components(
            component_detections, anomaly_detections, association_threshold
        )
        
        # Count association methods
        method_counts = {}
        for assoc in associations:
            method = assoc.get('method', 'unknown')
            method_counts[method] = method_counts.get(method, 0) + 1
        
        print(f"  Association methods: {method_counts}")
        
        # 4. Generate summary
        summary = {
            'total_components': len(component_detections),
            'total_anomalies': len(anomaly_detections),
            'associated_anomalies': len([a for a in associations if a['status'] == 'associated']),
            'unassociated_anomalies': len([a for a in associations if a['status'] == 'unassociated']),
            'association_methods': method_counts
        }
        
        # Count component types
        component_counts = {}
        for comp in component_detections:
            comp_class = comp['class']
            component_counts[comp_class] = component_counts.get(comp_class, 0) + 1
        
        # Count anomaly types
        anomaly_counts = {}
        for anom in anomaly_detections:
            anom_class = anom['class']
            anomaly_counts[anom_class] = anomaly_counts.get(anom_class, 0) + 1
        
        return {
            'image_path': image_path,
            'image_name': image_name,
            'components': component_detections,
            'anomalies': anomaly_detections,
            'associations': associations,
            'summary': summary,
            'component_counts': component_counts,
            'anomaly_counts': anomaly_counts
        }
    
    def draw_combined_results(self, image_path: str, results: Dict, output_path: str):
        """
        Draw both components and anomalies with associations on the image
        """
        image = cv2.imread(image_path)
        
        # Component colors (blue tones)
        component_colors = {
            'blade': (255, 100, 0),      # Light blue
            'tower': (255, 0, 0),        # Blue  
            'hub': (200, 200, 0),        # Cyan
            'nacelle': (150, 150, 0),    # Dark cyan
            'default': (255, 0, 0)       # Blue
        }
        
        # Anomaly colors (same as your system)
        anomaly_colors = {
            'crack': (0, 0, 255),        # Red
            'damage': (255, 0, 0),       # Blue
            'erosion': (0, 165, 255),    # Orange
            'corrosion': (128, 0, 128),  # Purple
            'shoe mark': (0, 255, 255),  # Yellow
            'default': (0, 255, 0)       # Green
        }
        
        # Draw components first (thinner lines)
        for comp in results['components']:
            bbox = comp['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            color = component_colors.get(comp['class'], component_colors['default'])
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            label = f"{comp['class']}: {comp['confidence']:.2f}"
            cv2.putText(image, label, (x1, y1-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw anomalies with association info (thicker lines)
        for assoc in results['associations']:
            anomaly = assoc['anomaly']
            component = assoc['component']
            
            bbox = anomaly['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            
            if assoc['status'] == 'associated':
                color = anomaly_colors.get(anomaly['class'], anomaly_colors['default'])
                label = f"{anomaly['class']} in {component['class']}: {anomaly['confidence']:.2f}"
            else:
                color = (0, 0, 255)  # Red for unassociated
                label = f"{anomaly['class']} (isolated): {anomaly['confidence']:.2f}"
            
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
            cv2.putText(image, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Save annotated image
        cv2.imwrite(output_path, image)
        print(f"Combined results image saved: {output_path}")
    
    def run_inference_on_folder(self, source_folder: str, output_dir: str = "advanced_combined_results"):
        """
        Run advanced combined inference on all images in a folder
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"{output_dir}_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        
        # Find all images
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        image_files = [f for f in os.listdir(source_folder) 
                      if f.lower().endswith(image_extensions)]
        
        if not image_files:
            print(f"No images found in {source_folder}")
            return
        
        print(f"Found {len(image_files)} images to process")
        
        all_results = []
        
        for image_file in image_files:
            image_path = os.path.join(source_folder, image_file)
            
            try:
                # Process image
                results = self.process_single_image(
                    image_path, 
                    output_dir=output_dir,
                    save_slices=True
                )
                all_results.append(results)
                
                # Draw and save annotated image
                output_image_path = os.path.join(output_dir, f"combined_{image_file}")
                self.draw_combined_results(image_path, results, output_image_path)
                
                # Print summary for this image
                summary = results['summary']
                print(f"  Results: {summary['total_components']} components, "
                      f"{summary['total_anomalies']} anomalies, "
                      f"{summary['associated_anomalies']} associated")
                
            except Exception as e:
                print(f"Error processing {image_file}: {e}")
                continue
        
        # Save detailed JSON results
        json_path = os.path.join(output_dir, "advanced_combined_results.json")
        with open(json_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Generate simplified anomaly-focused JSON
        self.generate_simplified_anomaly_results(all_results, output_dir)
        
        # Generate summary report
        self.generate_advanced_summary_report(all_results, output_dir)
        
        print(f"\nAdvanced inference completed!")
        print(f"Results saved in: {output_dir}")
    
    def generate_simplified_anomaly_results(self, all_results: List[Dict], output_dir: str):
        """
        Generate simplified anomaly-focused JSON format
        
        Output format:
        {
          "image_name": {
            "anomaly_1": {
              "name": "crack",
              "confidence": 0.85,
              "bbox": [x1, y1, x2, y2],
              "component": "blade"
            },
            "anomaly_2": {
              "name": "erosion", 
              "confidence": 0.67,
              "bbox": [x1, y1, x2, y2],
              "component": "tower"
            }
          }
        }
        """
        simplified_results = {}
        
        print("Generating simplified anomaly-focused results...")
        
        for image_result in all_results:
            image_name = image_result['image_name']
            
            # Initialize image entry
            simplified_results[image_name] = {}
            
            # Process each association (which contains anomaly + component info)
            anomaly_counter = 1
            
            for association in image_result['associations']:
                anomaly = association['anomaly']
                component = association['component']
                
                # Create anomaly entry
                anomaly_key = f"anomaly_{anomaly_counter}"
                
                anomaly_entry = {
                    "name": anomaly['class'],
                    "confidence": round(anomaly['confidence'], 3),
                    "bbox": [round(coord, 2) for coord in anomaly['bbox']],
                    "component": component['class'] if component else "unassociated",
                    "association_method": association.get('method', 'unknown'),
                    "association_score": association.get('score', 0.0)
                }
                
                simplified_results[image_name][anomaly_key] = anomaly_entry
                anomaly_counter += 1
        
        # Save simplified results
        simplified_path = os.path.join(output_dir, "simplified_anomaly_results.json")
        with open(simplified_path, 'w') as f:
            json.dump(simplified_results, f, indent=2)
        
        print(f"Simplified anomaly results saved: {simplified_path}")
        
        # Generate component-specific reports
        self.generate_component_specific_reports(simplified_results, output_dir)
        
        # Display sample simplified results
        self.display_simplified_sample(simplified_results, num_samples=2)
        
        # Print simplified summary
        total_images = len(simplified_results)
        total_anomalies = sum(len(anomalies) for anomalies in simplified_results.values())
        
        print(f"Simplified format summary:")
        print(f"  Total images: {total_images}")
        print(f"  Total anomalies: {total_anomalies}")
        
        return simplified_results
    
    def generate_component_specific_reports(self, simplified_results: Dict, output_dir: str):
        """
        Generate component-specific reports showing anomalies for each component type
        """
        component_reports = {}
        
        # Group anomalies by component
        for image_name, anomalies in simplified_results.items():
            for anomaly_key, anomaly_data in anomalies.items():
                component = anomaly_data['component']
                
                if component not in component_reports:
                    component_reports[component] = []
                
                component_reports[component].append({
                    'image': image_name,
                    'anomaly_id': anomaly_key,
                    'name': anomaly_data['name'],
                    'confidence': anomaly_data['confidence'],
                    'bbox': anomaly_data['bbox']
                })
        
        # Save component-specific reports
        for component, anomalies in component_reports.items():
            report_path = os.path.join(output_dir, f"{component}_anomalies.json")
            with open(report_path, 'w') as f:
                json.dump({
                    'component': component,
                    'total_anomalies': len(anomalies),
                    'anomalies': anomalies
                }, f, indent=2)
            
            print(f"Component report saved: {report_path} ({len(anomalies)} anomalies)")
    
    def display_simplified_sample(self, simplified_results: Dict, num_samples: int = 2):
        """
        Display sample results from simplified format to show the structure
        """
        print(f"\n=== SAMPLE SIMPLIFIED RESULTS (showing {num_samples} images) ===")
        
        sample_images = list(simplified_results.keys())[:num_samples]
        
        for image_name in sample_images:
            print(f"\nImage: {image_name}")
            anomalies = simplified_results[image_name]
            
            if not anomalies:
                print("  No anomalies detected")
                continue
            
            for anomaly_key, anomaly_data in anomalies.items():
                print(f"  {anomaly_key}:")
                print(f"    name: {anomaly_data['name']}")
                print(f"    confidence: {anomaly_data['confidence']}")
                print(f"    bbox: {anomaly_data['bbox']}")
                print(f"    component: {anomaly_data['component']}")
    
    def generate_advanced_summary_report(self, all_results: List[Dict], output_dir: str):
        """
        Generate an advanced summary report
        """
        # Collect statistics
        total_images = len(all_results)
        total_components = sum(r['summary']['total_components'] for r in all_results)
        total_anomalies = sum(r['summary']['total_anomalies'] for r in all_results)
        total_associated = sum(r['summary']['associated_anomalies'] for r in all_results)
        
        # Component-anomaly associations
        component_anomaly_pairs = {}
        component_stats = {}
        anomaly_stats = {}
        
        for result in all_results:
            # Count components
            for comp_type, count in result['component_counts'].items():
                component_stats[comp_type] = component_stats.get(comp_type, 0) + count
            
            # Count anomalies
            for anom_type, count in result['anomaly_counts'].items():
                anomaly_stats[anom_type] = anomaly_stats.get(anom_type, 0) + count
            
            # Count associations
            for assoc in result['associations']:
                if assoc['status'] == 'associated':
                    component = assoc['component']['class']
                    anomaly = assoc['anomaly']['class']
                    pair = f"{anomaly} in {component}"
                    component_anomaly_pairs[pair] = component_anomaly_pairs.get(pair, 0) + 1
        
        # Write advanced summary report
        report_path = os.path.join(output_dir, "advanced_summary_report.txt")
        with open(report_path, 'w') as f:
            f.write("ADVANCED COMBINED WIND TURBINE INFERENCE SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("OVERVIEW:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total images processed: {total_images}\n")
            f.write(f"Total components detected: {total_components}\n")
            f.write(f"Total anomalies detected: {total_anomalies}\n")
            f.write(f"Associated anomalies: {total_associated}\n")
            f.write(f"Unassociated anomalies: {total_anomalies - total_associated}\n")
            f.write(f"Association rate: {(total_associated/total_anomalies)*100:.1f}%\n\n")
            
            f.write("COMPONENT STATISTICS:\n")
            f.write("-" * 25 + "\n")
            for comp_type, count in sorted(component_stats.items()):
                f.write(f"{comp_type}: {count} detections\n")
            f.write("\n")
            
            f.write("ANOMALY STATISTICS:\n")
            f.write("-" * 22 + "\n")
            for anom_type, count in sorted(anomaly_stats.items()):
                f.write(f"{anom_type}: {count} detections\n")
            f.write("\n")
            
            f.write("COMPONENT-ANOMALY ASSOCIATIONS:\n")
            f.write("-" * 35 + "\n")
            for pair, count in sorted(component_anomaly_pairs.items(), key=lambda x: x[1], reverse=True):
                f.write(f"{pair}: {count} occurrences\n")
        
        print(f"Advanced summary report saved: {report_path}")

# Example usage and test function
def main():
    """Process a single image with advanced combined inference"""
    print("Advanced Combined Wind Turbine Inference - Single Image")
    print("=" * 60)
    
    # ========================================
    # CONFIGURATION - SET YOUR IMAGE PATH HERE
    # ========================================
    
    # Set your image path here (replace with your actual image path)
    image_path = "image.png"  # 👈 CHANGE THIS PATH
    
    # Optional settings (you can modify these)
    components_conf = 0.7        # Confidence threshold for components detection
    anomaly_conf = 0.25         # Confidence threshold for anomaly detection
    association_threshold = 0.1  # IoU threshold for association (not used in new logic)
    iou_threshold = 0.4         # IoU threshold for NMS overlap removal
    save_slices = True          # Save detected slice images
    output_directory = "single_image_results"  # Output directory
    
    # ========================================
    # PROCESSING - NO NEED TO CHANGE BELOW
    # ========================================
    
    print(f"📸 Processing image: {image_path}")
    print(f"🎯 Components confidence: {components_conf}")
    print(f"🎯 Anomaly confidence: {anomaly_conf}")
    print(f"💾 Save slices: {save_slices}")
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        print("Please update the image_path variable in the main() function")
        return 1
    
    # Initialize the system
    try:
        advanced_inference = AdvancedCombinedWindTurbineInference(
            components_model_path="parts_model.pt",
            anomaly_model_path="best_data_patch_v8s.pt",
            slice_size=1024
        )
        
        # Create output directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"{output_directory}_{timestamp}"
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"📁 Output directory: {output_dir}")
        
        # Process the single image
        results = advanced_inference.process_single_image(
            image_path=image_path,
            components_conf=components_conf,
            anomaly_conf=anomaly_conf,
            iou_threshold=iou_threshold,
            association_threshold=association_threshold,
            save_slices=save_slices,
            output_dir=output_dir
        )
        
        # Save detailed results
        json_path = os.path.join(output_dir, "detailed_results.json")
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Generate simplified results
        simplified_results = {results['image_name']: {}}
        anomaly_counter = 1
        
        for association in results['associations']:
            anomaly = association['anomaly']
            component = association['component']
            
            anomaly_key = f"anomaly_{anomaly_counter}"
            anomaly_entry = {
                "name": anomaly['class'],
                "confidence": round(anomaly['confidence'], 3),
                "bbox": [round(coord, 2) for coord in anomaly['bbox']],
                "component": component['class'] if component else "unassociated",
                "association_method": association.get('method', 'unknown'),
                "association_score": association.get('score', 0.0)
            }
            
            simplified_results[results['image_name']][anomaly_key] = anomaly_entry
            anomaly_counter += 1
        
        # Save simplified results
        simplified_path = os.path.join(output_dir, "simplified_results.json")
        with open(simplified_path, 'w') as f:
            json.dump(simplified_results, f, indent=2)
        
        # Draw and save annotated image
        output_image_path = os.path.join(output_dir, f"annotated_{results['image_name']}")
        advanced_inference.draw_combined_results(image_path, results, output_image_path)
        
        # Print detailed summary
        print(f"\n=== PROCESSING COMPLETED ===")
        print(f"📸 Image: {results['image_name']}")
        print(f"🏗️  Components found: {results['summary']['total_components']}")
        print(f"🔍 Anomalies found: {results['summary']['total_anomalies']}")
        print(f"🔗 Associated anomalies: {results['summary']['associated_anomalies']}")
        print(f"❓ Unassociated anomalies: {results['summary']['unassociated_anomalies']}")
        
        # Print association methods breakdown
        method_counts = results['summary']['association_methods']
        print(f"\n📊 Association Methods:")
        for method, count in method_counts.items():
            print(f"   {method}: {count}")
        
        # Print component breakdown
        if results['component_counts']:
            print(f"\n🏗️  Component Types:")
            for comp_type, count in results['component_counts'].items():
                print(f"   {comp_type}: {count}")
        
        # Print anomaly breakdown
        if results['anomaly_counts']:
            print(f"\n🔍 Anomaly Types:")
            for anom_type, count in results['anomaly_counts'].items():
                print(f"   {anom_type}: {count}")
        
        # Print detailed associations
        if results['associations']:
            print(f"\n🔗 Detailed Associations:")
            for i, assoc in enumerate(results['associations'], 1):
                anomaly = assoc['anomaly']
                component = assoc['component']
                method = assoc.get('method', 'unknown')
                score = assoc.get('score', 0.0)
                
                if component:
                    print(f"   {i:2d}. {anomaly['class']} → {component['class']} "
                          f"(method: {method}, score: {score:.3f}, conf: {anomaly['confidence']:.3f})")
                else:
                    print(f"   {i:2d}. {anomaly['class']} → unassociated "
                          f"(conf: {anomaly['confidence']:.3f})")
        
        print(f"\n📁 Results saved in: {output_dir}")
        print(f"   📄 detailed_results.json - Complete detailed results")
        print(f"   📄 simplified_results.json - Your requested format")
        print(f"   🖼️  annotated_{results['image_name']} - Annotated image")
        if save_slices:
            print(f"   📂 {os.path.splitext(results['image_name'])[0]}_slices/ - Individual slice images")
        
        print(f"\n✅ Processing completed successfully!")
        
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    main()