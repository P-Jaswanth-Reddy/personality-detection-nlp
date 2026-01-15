# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from langdetect import detect
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob

nltk.download(['punkt', 'vader_lexicon', 'stopwords'], quiet=True)

class EnhancedPersonalityDetector:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.tfidf = TfidfVectorizer(max_features=100, stop_words='english')
        self.sia = SentimentIntensityAnalyzer()
        self.traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
        
    def detect_language(self, text):
        try:
            lang = detect(text)
            return lang if lang in ['en', 'hi', 'te'] else 'en'
        except:
            return 'en'
    
    def extract_linguistic_features(self, text):
        """Extract comprehensive linguistic features from text"""
        features = []
        
        # Basic text statistics
        features.append(len(text))  # Total characters
        features.append(len(text.split()))  # Word count
        features.append(len(text) / max(1, len(text.split())))  # Average word length
        features.append(text.count('!'))  # Exclamation marks (emotionality)
        features.append(text.count('?'))  # Question marks (inquisitiveness)
        
        # Sentence-level features
        sentences = nltk.sent_tokenize(text)
        features.append(len(sentences))  # Number of sentences
        if sentences:
            features.append(np.mean([len(sent.split()) for sent in sentences]))  # Avg sentence length
        else:
            features.append(0)
        
        # Sentiment analysis
        sentiment = self.sia.polarity_scores(text)
        features.extend([sentiment['neg'], sentiment['neu'], sentiment['pos'], sentiment['compound']])
        
        # TextBlob features
        try:
            blob = TextBlob(text)
            features.append(blob.sentiment.polarity)
            features.append(blob.sentiment.subjectivity)
        except:
            features.extend([0, 0])
        
        # Vocabulary richness (simplified)
        words = text.lower().split()
        if words:
            unique_ratio = len(set(words)) / len(words)
            features.append(unique_ratio)
        else:
            features.append(0)
        
        # Personal pronoun usage (indicator of focus)
        personal_pronouns = len(re.findall(r'\b(I|me|my|mine|we|us|our|ours)\b', text, re.I))
        features.append(personal_pronouns)
        
        # Future/past tense indicators
        future_words = len(re.findall(r'\b(will|shall|going to|gonna)\b', text, re.I))
        past_words = len(re.findall(r'\b(was|were|did|had|ed\b)', text, re.I))
        features.extend([future_words, past_words])
        
        # Emotional words count
        positive_words = len(re.findall(r'\b(good|great|excellent|happy|joy|love|nice|positive|wonderful|amazing)\b', text, re.I))
        negative_words = len(re.findall(r'\b(bad|terrible|awful|sad|hate|angry|negative|horrible|worst)\b', text, re.I))
        features.extend([positive_words, negative_words])
        
        return np.array(features)
    
    def create_balanced_training_data(self):
        """Create more balanced and realistic training data"""
        print("Creating balanced training data...")
        
        # Base personality archetypes with realistic patterns
        archetypes = {
            'Creative_Explorer': {
                'scores': [0.85, 0.45, 0.60, 0.55, 0.40],
                'text_patterns': [
                    "I love exploring new ideas and creative projects that challenge conventional thinking",
                    "Imagination and innovation drive my passion for discovering novel solutions",
                    "Artistic expression and philosophical discussions fascinate me endlessly"
                ]
            },
            'Organized_Planner': {
                'scores': [0.40, 0.90, 0.35, 0.60, 0.45],
                'text_patterns': [
                    "I need structure and organization in everything I plan and execute",
                    "Being responsible and meeting deadlines is extremely important to me",
                    "Detailed schedules and systematic approaches make me feel secure"
                ]
            },
            'Social_Butterfly': {
                'scores': [0.55, 0.40, 0.88, 0.70, 0.35],
                'text_patterns': [
                    "I thrive in social situations and love meeting new people at parties",
                    "Energy and excitement fill me when I'm surrounded by friends and activities",
                    "Group projects and team collaborations are where I feel most alive"
                ]
            },
            'Compassionate_Helper': {
                'scores': [0.50, 0.55, 0.45, 0.92, 0.40],
                'text_patterns': [
                    "Helping others and showing kindness brings me genuine happiness",
                    "I always try to understand different perspectives and support people",
                    "Cooperation and harmony in relationships are my top priorities"
                ]
            },
            'Sensitive_Thinker': {
                'scores': [0.60, 0.50, 0.30, 0.45, 0.87],
                'text_patterns': [
                    "Sometimes I worry excessively about things that might go wrong",
                    "Emotional sensitivity makes me deeply affected by criticism",
                    "Anxiety and stress can overwhelm me in uncertain situations"
                ]
            },
            'Balanced_Realist': {
                'scores': [0.65, 0.65, 0.65, 0.65, 0.35],
                'text_patterns': [
                    "I approach life with practical creativity and thoughtful planning",
                    "Balance between work and social life is important for my wellbeing",
                    "I adapt to situations with reasonable flexibility and stability"
                ]
            }
        }
        
        texts = []
        traits_data = []
        
        np.random.seed(42)
        
        # Generate samples for each archetype
        samples_per_archetype = 400
        
        for archetype, data in archetypes.items():
            base_scores = data['scores']
            patterns = data['text_patterns']
            
            for _ in range(samples_per_archetype):
                # Select a base pattern and modify it
                base_text = np.random.choice(patterns)
                
                # Add variations to the text
                variations = [
                    "This is really interesting to me.",
                    "I feel strongly about this.",
                    "In my experience, this works well.",
                    "I've noticed this pattern before.",
                    "This aligns with my perspective."
                ]
                
                if np.random.random() > 0.7:
                    base_text += " " + np.random.choice(variations)
                
                texts.append(base_text)
                
                # Add some noise to personality scores
                noise = np.random.normal(0, 0.1, 5)
                noisy_scores = base_scores + noise
                noisy_scores = np.clip(noisy_scores, 0.1, 0.95)
                
                # Normalize to make more realistic distribution
                noisy_scores = noisy_scores / np.sum(noisy_scores) * 2.5
                traits_data.append(noisy_scores)
        
        return texts, np.array(traits_data)
    
    def train_model(self):
        print("Training enhanced personality model...")
        
        # Create realistic training data
        texts, traits = self.create_balanced_training_data()
        
        # Extract features from all texts
        features_list = []
        for text in texts:
            features = self.extract_linguistic_features(text)
            features_list.append(features)
        
        features_array = np.array(features_list)
        
        # Scale features
        self.scaler.fit(features_array)
        features_scaled = self.scaler.transform(features_array)
        
        # Train model with better parameters
        self.model = RandomForestRegressor(
            n_estimators=150, 
            max_depth=20,
            min_samples_split=3,
            min_samples_leaf=1,
            random_state=42,
            max_features='sqrt'
        )
        
        self.model.fit(features_scaled, traits)
        print("Enhanced model trained successfully!")
        return True
    
    def predict_personality(self, text):
        if self.model is None:
            self.train_model()
        
        lang = self.detect_language(text)
        
        # Extract features
        features = self.extract_linguistic_features(text)
        features = features.reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        # Make prediction
        predictions = self.model.predict(features_scaled)[0]
        
        # Ensure scores are positive and normalized
        predictions = np.clip(predictions, 0.01, 0.99)
        predictions = predictions / np.sum(predictions)  # Normalize to sum to 1
        
        result = {
            'traits': {}, 
            'language': lang, 
            'dominant_trait': None,
            'confidence': {},
            'interpretation': {}
        }
        
        for i, trait in enumerate(self.traits):
            score = predictions[i]
            result['traits'][trait] = score
            
            # Confidence levels
            if score >= 0.25:
                result['confidence'][trait] = "High"
            elif score >= 0.18:
                result['confidence'][trait] = "Medium"
            else:
                result['confidence'][trait] = "Low"
            
            # Interpretations
            if trait == 'Openness':
                if score > 0.22:
                    result['interpretation'][trait] = "Creative, curious, open to new experiences"
                elif score > 0.15:
                    result['interpretation'][trait] = "Balanced between conventional and creative"
                else:
                    result['interpretation'][trait] = "Practical, conventional, prefers routine"
            elif trait == 'Conscientiousness':
                if score > 0.22:
                    result['interpretation'][trait] = "Organized, responsible, disciplined"
                elif score > 0.15:
                    result['interpretation'][trait] = "Moderately organized and reliable"
                else:
                    result['interpretation'][trait] = "Spontaneous, flexible, casual"
            elif trait == 'Extraversion':
                if score > 0.22:
                    result['interpretation'][trait] = "Sociable, energetic, outgoing"
                elif score > 0.15:
                    result['interpretation'][trait] = "Balanced social energy"
                else:
                    result['interpretation'][trait] = "Reserved, thoughtful, enjoys solitude"
            elif trait == 'Agreeableness':
                if score > 0.22:
                    result['interpretation'][trait] = "Cooperative, compassionate, trusting"
                elif score > 0.15:
                    result['interpretation'][trait] = "Generally agreeable and cooperative"
                else:
                    result['interpretation'][trait] = "Analytical, skeptical, direct"
            elif trait == 'Neuroticism':
                if score > 0.22:
                    result['interpretation'][trait] = "Sensitive, emotional, reactive"
                elif score > 0.15:
                    result['interpretation'][trait] = "Moderately emotionally responsive"
                else:
                    result['interpretation'][trait] = "Resilient, calm, emotionally stable"
        
        result['dominant_trait'] = self.traits[np.argmax(predictions)]
        
        return result
    
    def show_results(self, result, text):
        print(f"\n{'='*60}")
        print(f"PERSONALITY ANALYSIS RESULTS")
        print(f"{'='*60}")
        print(f"Language: {result['language'].upper()}")
        print(f"Text analyzed: {text[:100]}{'...' if len(text) > 100 else ''}")
        print(f"\nPersonality Traits:")
        print(f"{'-'*40}")
        
        for trait in self.traits:
            score = result['traits'][trait]
            confidence = result['confidence'][trait]
            interpretation = result['interpretation'][trait]
            
            # Create visual bar (adjusted for normalized scores)
            bar_length = int(score * 40)  # Scale up for visibility
            bar = "█" * bar_length + "░" * (40 - bar_length)
            
            print(f"{trait:<20}: {score:.3f} [{bar}] ({confidence})")
            print(f"{' ':>22} {interpretation}")
            print()
        
        print(f"Dominant Personality: {result['dominant_trait']}")
        print(f"{'='*60}")
    
    def plot_personality_radar(self, result):
        """Create a radar chart of personality traits"""
        try:
            traits = list(result['traits'].keys())
            scores = list(result['traits'].values())
            
            # Number of variables
            N = len(traits)
            
            # What will be the angle of each axis in the plot
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]  # Complete the circle
            
            # Initialise the spider plot
            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
            
            # Draw one axe per variable and add labels
            plt.xticks(angles[:-1], traits, color='grey', size=10)
            
            # Draw ylabels
            ax.set_rlabel_position(0)
            plt.yticks([0.1, 0.2, 0.3, 0.4], ["0.1", "0.2", "0.3", "0.4"], color="grey", size=8)
            plt.ylim(0, 0.5)
            
            # Plot data
            scores += scores[:1]  # Complete the circle
            ax.plot(angles, scores, linewidth=2, linestyle='solid', label='Personality Profile')
            ax.fill(angles, scores, 'b', alpha=0.1)
            
            # Add a title
            plt.title('Personality Traits Radar Chart', size=16, color='blue', y=1.1)
            
            # Add a legend
            plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Could not display radar chart: {e}")

def main():
    detector = EnhancedPersonalityDetector()
    
    # Test samples with different personality indicators
    test_samples = [
        "I love exploring new creative projects and imagining innovative solutions to complex problems! This is so exciting and wonderful!",
        "I need to organize my schedule carefully and make sure everything is planned perfectly for maximum efficiency and completion.",
        "I enjoy social gatherings and meeting new people at parties with friends! The energy and excitement is amazing!",
        "I always try to help others and be kind and understanding in difficult situations. Supporting people brings me joy.",
        "Sometimes I worry too much and feel anxious about things that might go wrong. This stress can be overwhelming.",
        "मुझे नई कलात्मक परियोजनाओं का पता लगाना और नए विचारों के साथ प्रयोग करना पसंद है",
        "నాకు సామాజిక కార్యక్రమాలు ఇష్టం మరియు నేను కొత్త మందిని కలవడాన్ని ఆస్వాదిస్తాను"
    ]
    
    print("Testing Enhanced Personality Detector...")
    print("This may take a moment to train the model...")
    
    for i, text in enumerate(test_samples, 1):
        print(f"\nSample {i}:")
        result = detector.predict_personality(text)
        detector.show_results(result, text)
        
        # Show radar chart for the first sample only to avoid multiple plots
        if i == 1:
            try:
                detector.plot_personality_radar(result)
            except Exception as e:
                print(f"Note: Radar chart not available: {e}")
    
    print("\nEnter your own text for personality analysis (type 'quit' to exit):")
    while True:
        user_text = input("\n> ")
        if user_text.lower() == 'quit':
            break
        if user_text.strip():
            result = detector.predict_personality(user_text)
            detector.show_results(result, user_text)
            try:
                detector.plot_personality_radar(result)
            except Exception as e:
                print(f"Note: Radar chart not available: {e}")

if __name__ == "__main__":
    main()