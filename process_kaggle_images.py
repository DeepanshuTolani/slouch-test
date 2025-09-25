"""
Process Kaggle Yoga Poses Dataset
Extract pose features from the downloaded yoga poses dataset
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import mediapipe as mp
from tqdm import tqdm
import pickle

class KaggleImageProcessor:
    def __init__(self):
        """Initialize the image processor"""
        self.data_dir = Path("kaggle_data/DATASET")
        self.output_dir = Path("kaggle_data")
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=2,
            enable_segmentation=False,
            min_detection_confidence=0.5
        )
        
        self.feature_names = [
            'head_forward_ratio', 'shoulder_angle', 'head_tilt', 'torso_angle',
            'head_height_ratio', 'shoulder_width_ratio', 'torso_length_ratio', 'head_shoulder_ratio'
        ]
    
    def extract_features_from_landmarks(self, landmarks, image_shape):
        """Extract posture features from MediaPipe landmarks"""
        try:
            h, w = image_shape[:2]
            
            # Get key landmarks
            nose = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.NOSE, h, w)
            left_shoulder = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_SHOULDER, h, w)
            right_shoulder = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.RIGHT_SHOULDER, h, w)
            left_ear = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_EAR, h, w)
            right_ear = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.RIGHT_EAR, h, w)
            left_hip = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_HIP, h, w)
            right_hip = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.RIGHT_HIP, h, w)
            
            if all([nose, left_shoulder, right_shoulder, left_ear, right_ear, left_hip, right_hip]):
                features = []
                
                # 1. Head position relative to shoulders
                head_center = ((left_ear[0] + right_ear[0]) / 2, (left_ear[1] + right_ear[1]) / 2)
                shoulder_center = ((left_shoulder[0] + right_shoulder[0]) / 2, (left_shoulder[1] + right_shoulder[1]) / 2)
                
                # Head forward distance (slouching indicator)
                head_forward = head_center[0] - shoulder_center[0]
                features.append(head_forward / w)  # Normalize by frame width
                
                # 2. Shoulder angle (should be horizontal)
                shoulder_angle = np.arctan2(right_shoulder[1] - left_shoulder[1], 
                                          right_shoulder[0] - left_shoulder[0])
                features.append(shoulder_angle)
                
                # 3. Head tilt
                head_tilt = np.arctan2(right_ear[1] - left_ear[1], right_ear[0] - left_ear[0])
                features.append(head_tilt)
                
                # 4. Torso angle (shoulder to hip)
                torso_center = ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
                torso_angle = np.arctan2(torso_center[1] - shoulder_center[1],
                                       torso_center[0] - shoulder_center[0])
                features.append(torso_angle)
                
                # 5. Head height relative to shoulders
                head_height_ratio = (shoulder_center[1] - head_center[1]) / h
                features.append(head_height_ratio)
                
                # 6. Shoulder width ratio
                shoulder_width = np.sqrt((right_shoulder[0] - left_shoulder[0])**2 + 
                                       (right_shoulder[1] - left_shoulder[1])**2)
                shoulder_width_ratio = shoulder_width / w
                features.append(shoulder_width_ratio)
                
                # 7. Torso length ratio
                torso_length = np.sqrt((torso_center[0] - shoulder_center[0])**2 + 
                                     (torso_center[1] - shoulder_center[1])**2)
                torso_length_ratio = torso_length / h
                features.append(torso_length_ratio)
                
                # 8. Head-shoulder distance
                head_shoulder_dist = np.sqrt((head_center[0] - shoulder_center[0])**2 + 
                                           (head_center[1] - shoulder_center[1])**2)
                head_shoulder_ratio = head_shoulder_dist / h
                features.append(head_shoulder_ratio)
                
                return features
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def get_landmark_coords(self, landmarks, landmark_id, h, w):
        """Get normalized coordinates of a landmark"""
        try:
            landmark = landmarks.landmark[landmark_id]
            return (landmark.x * w, landmark.y * h)
        except:
            return None
    
    def process_images(self, max_images_per_class=200):
        """Process images and extract pose features"""
        print("🔄 Processing Kaggle Yoga Poses Dataset...")
        print("=" * 50)
        
        features_list = []
        labels_list = []
        
        # Process training data
        train_dir = self.data_dir / "TRAIN"
        
        if not train_dir.exists():
            print(f"❌ Training directory not found: {train_dir}")
            return None, None
        
        # Get all class directories
        class_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
        print(f"Found {len(class_dirs)} pose classes: {[d.name for d in class_dirs]}")
        
        processed_count = 0
        failed_count = 0
        
        for class_dir in class_dirs:
            class_name = class_dir.name
            print(f"\n📁 Processing class: {class_name}")
            
            # Get image files
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            image_files = []
            
            for ext in image_extensions:
                image_files.extend(list(class_dir.glob(f"*{ext}")))
                image_files.extend(list(class_dir.glob(f"*{ext.upper()}")))
            
            # Limit images per class
            image_files = image_files[:max_images_per_class]
            print(f"  Found {len(image_files)} images")
            
            for img_path in tqdm(image_files, desc=f"Processing {class_name}"):
                try:
                    # Read image
                    image = cv2.imread(str(img_path))
                    if image is None:
                        failed_count += 1
                        continue
                    
                    # Convert BGR to RGB
                    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    # Detect pose
                    results = self.pose.process(rgb_image)
                    
                    if results.pose_landmarks:
                        # Extract features
                        features = self.extract_features_from_landmarks(results.pose_landmarks, image.shape)
                        
                        if features is not None:
                            features_list.append(features)
                            labels_list.append(class_name)
                            processed_count += 1
                        else:
                            failed_count += 1
                    else:
                        failed_count += 1
                        
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    failed_count += 1
        
        print(f"\n✅ Successfully processed: {processed_count} images")
        print(f"❌ Failed to process: {failed_count} images")
        
        if processed_count == 0:
            print("❌ No images were successfully processed")
            return None, None
        
        return np.array(features_list), np.array(labels_list)
    
    def save_processed_data(self, features, labels):
        """Save processed data to CSV"""
        print("\n💾 Saving processed data...")
        
        # Convert to DataFrame
        df = pd.DataFrame(features, columns=self.feature_names)
        df['label'] = labels
        
        # Save to CSV
        output_file = self.output_dir / "kaggle_posture_data.csv"
        df.to_csv(output_file, index=False)
        
        print(f"✅ Processed data saved to: {output_file}")
        print(f"📊 Dataset summary:")
        print(f"  - Total samples: {len(df)}")
        print(f"  - Features: {len(self.feature_names)}")
        print(f"  - Classes: {df['label'].nunique()}")
        print(f"  - Class distribution:")
        print(df['label'].value_counts())
        
        return output_file

def main():
    """Main function to process Kaggle dataset"""
    print("🎯 Processing Kaggle Yoga Poses Dataset")
    print("=" * 60)
    
    # Initialize processor
    processor = KaggleImageProcessor()
    
    # Process images
    features, labels = processor.process_images(max_images_per_class=150)
    
    if features is not None:
        # Save processed data
        output_file = processor.save_processed_data(features, labels)
        
        print("\n✅ Dataset processing complete!")
        print(f"📁 Output file: {output_file}")
        print("\n🚀 Next steps:")
        print("1. Run: python train_with_kaggle_data.py")
        print("2. Run: python statistical_analysis.py")
        print("3. Print your enhanced poster!")
    else:
        print("\n❌ Failed to process dataset")
        print("Please check if the dataset was downloaded correctly")

if __name__ == "__main__":
    main()
