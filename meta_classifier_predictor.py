import re
import numpy as np
import pandas as pd
import joblib

class MetaClassifierPredictor:
    def __init__(self, model_path='production_model.joblib'):
        """
        Load trained model for predictions with ALL features
        """
        self.pipeline = joblib.load(model_path)
        self.feature_processor = self.pipeline['feature_processor']
        self.feature_selector = self.pipeline['feature_selector']
        self.model = self.pipeline['model']
        self.feature_names = self.pipeline['feature_names']
        print(f"✅ Model loaded with {len(self.feature_names)} features")
        
    def predict(self, bydoc_text, xg_prediction, bert_prediction, use_agreement_rule=True):
        """
        Simple prediction interface with agreement rule
        
        Args:
            bydoc_text (str): Text from ByDoc
            xg_prediction (str): Prediction from XGBoost model
            bert_prediction (str): Prediction from BERT model
            use_agreement_rule (bool): If True, return direct answer when models agree
            
        Returns:
            str: Final prediction
        """
        # Apply agreement rule: if both models agree, use their answer
        if use_agreement_rule and xg_prediction == bert_prediction:
            print(f"✅ Models agree: '{xg_prediction}' - using direct answer")
            return xg_prediction
        
        # Otherwise, use meta-classifier
        print("🤔 Models disagree - using meta-classifier...")
        return self._predict_with_meta_classifier(bydoc_text, xg_prediction, bert_prediction)
    
    def _predict_with_meta_classifier(self, bydoc_text, xg_prediction, bert_prediction):
        """Use meta-classifier for prediction"""
        # Create features (ALL features from training)
        features = self._create_features(bydoc_text, xg_prediction, bert_prediction)
        
        # Select features
        features_selected = self.feature_selector.transform(features)
        
        # Predict
        prediction_encoded = self.model.predict(features_selected)[0]
        prediction = self.feature_processor['answer_encoder'].inverse_transform([prediction_encoded])[0]
        
        return prediction
    
    def _create_features(self, bydoc_text, xg_pred, bert_pred):
        """Create ALL features for single prediction"""
        # Process model predictions
        xg_features = self._process_single_model_pred(xg_pred, 'vri_name_XG')
        bert_features = self._process_single_model_pred(bert_pred, 'vri_name_Bert')
        
        # Process ByDoc (ALL features)
        bydoc_features = self._extract_single_bydoc_features(bydoc_text)
        
        # Combine all features
        all_features = pd.concat([xg_features, bert_features, bydoc_features], axis=1)
        
        # Ensure all training features are present
        for feature in self.feature_names:
            if feature not in all_features.columns:
                all_features[feature] = 0
                
        return all_features[self.feature_names]
    
    def _process_single_model_pred(self, prediction, model_name):
        """Process single model prediction to features with unknown handling"""
        encoder = self.feature_processor['label_encoders'][model_name]
        known_classes = self.feature_processor['known_classes'][model_name]
        
        n_classes = len(encoder.classes_)
        one_hot = np.zeros((1, n_classes + 1))  # +1 for unknown
        
        if prediction in known_classes:
            encoded_val = encoder.transform([prediction])[0]
            one_hot[0, encoded_val] = 1
        else:
            one_hot[0, -1] = 1  # Set unknown column
        
        feature_names = [f"{model_name}_{cls}" for cls in encoder.classes_]
        feature_names.append(f"{model_name}_UNKNOWN")
        
        return pd.DataFrame(one_hot, columns=feature_names)
    
    def _extract_single_bydoc_features(self, text):
        """Extract ALL comprehensive features from single ByDoc text"""
        if pd.isna(text):
            text = ""
            
        text = str(text).lower()
        features = {}

        # 1. Basic Text Statistics
        features['doc_length'] = len(text)
        features['word_count'] = len(text.split())
        features['char_count'] = len(text.replace(' ', ''))
        features['avg_word_length'] = features['char_count'] / max(1, features['word_count'])
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        features['avg_sentence_length'] = features['word_count'] / max(1, features['sentence_count'])

        # 2. Character-level features
        features['digit_count'] = sum(c.isdigit() for c in text)
        features['letter_count'] = sum(c.isalpha() for c in text)
        features['space_count'] = sum(c.isspace() for c in text)
        features['punctuation_count'] = sum(c in '.,!?;:"()[]{}' for c in text)
        features['uppercase_count'] = sum(c.isupper() for c in text)

        # 3. Special Pattern Detection
        features['has_cyrillic'] = int(bool(re.search('[а-яА-Я]', text)))
        features['cyrillic_ratio'] = len(re.findall('[а-яА-Я]', text)) / max(1, len(text))
        features['has_numbers'] = int(bool(re.search(r'\d', text)))
        features['has_special_chars'] = int(bool(re.search(r'[№#@$%&*+=]', text)))
        features['has_quotes'] = int('"' in text or "'" in text)
        features['has_brackets'] = int('(' in text or '[' in text or '{' in text)

        # 4. Domain-Specific Keywords (ALL domains)
        domain_categories = {
            'agriculture': [
                'сельскохозяйственный', 'фермер', 'пашня', 'скотоводство', 'растениеводство',
                'зернов', 'посев', 'урожай', 'сенокос', 'пастбищ', 'агро', 'ферм', 'крс',
                'птиц', 'овощ', 'сад', 'огород', 'посадк', 'уборочн', 'зерно', 'корм'
            ],
            'transport': [
                'транспорт', 'автомобиль', 'дорог', 'гараж', 'парковк', 'авто', 'машина',
                'трасс', 'шоссе', 'мост', 'тоннель', 'развязк', 'стоянк', 'заправк',
                'лэп', 'лини', 'магистрал', 'трубопровод', 'железнодорожн'
            ],
            'trade': [
                'торговл', 'магазин', 'продаж', 'коммерческ', 'предприниматель',
                'рынок', 'лавк', 'павильон', 'киоск', 'бутик', 'супермаркет', 'гипермаркет',
                'розничн', 'оптов', 'закуп', 'сбыт', 'оборот', 'выручк', 'доход'
            ],
            'construction': [
                'строительств', 'здан', 'сооружен', 'постройк', 'возведен', 'проект',
                'объект', 'стройк', 'ремонт', 'реконструкц', 'монтаж', 'установк',
                'фундамент', 'крыш', 'стен', 'перекрыт', 'отделк', 'фасад'
            ],
            'industrial': [
                'производств', 'промышлен', 'завод', 'фабрик', 'цех', 'предприят',
                'изготовлен', 'выпуск', 'продукц', 'технолог', 'оборудован',
                'станок', 'конвейер', 'сырь', 'материал', 'комплектующ'
            ],
            'residential': [
                'жил', 'дом', 'квартир', 'поселок', 'усадьб', 'коттедж', 'таунхаус',
                'многоквартирн', 'общежит', 'гостиниц', 'отель', 'аренд', 'проживан',
                'коммунал', 'бытов', 'сануз', 'кухн', 'спальн', 'гостин'
            ],
            'public': [
                'обществен', 'административ', 'офис', 'учрежден', 'управлен',
                'делов', 'бизнес', 'центр', 'компани', 'организац', 'фирм',
                'корпор', 'холдинг', 'контор', 'приемн', 'кабинет', 'секретар'
            ],
            'medical': [
                'медицин', 'больни', 'поликлиник', 'здравоохранен', 'врач',
                'пациент', 'лечен', 'диагност', 'амбулатор', 'стационар',
                'терапевт', 'хирург', 'стоматолог', 'аптек', 'лекарств'
            ],
            'education': [
                'образовани', 'школ', 'детский сад', 'учебн', 'училищ',
                'колледж', 'техникум', 'вуз', 'университет', 'академи',
                'курс', 'обучен', 'преподаван', 'ученик', 'студент', 'лекц'
            ],
            'utilities': [
                'коммунальн', 'водопровод', 'канализац', 'электр', 'тепло',
                'газ', 'отоплен', 'водоснабжен', 'энерг', 'сет', 'труб',
                'котельн', 'подстанц', 'трансформатор', 'насос', 'фильтр'
            ]
        }

        # Count occurrences in each domain
        for domain, keywords in domain_categories.items():
            count = 0
            for keyword in keywords:
                count += text.count(keyword)
            features[f'{domain}_keyword_count'] = count
            features[f'has_{domain}'] = int(count > 0)

        # 5. Structural Patterns
        features['has_quoted_phrases'] = len(re.findall(r'"[^"]*"', text))
        features['has_numbered_lists'] = len(re.findall(r'\d+\.\s', text))
        features['has_dashes'] = text.count('-')
        features['has_slashes'] = text.count('/')

        # 6. Location & Geographic indicators
        location_indicators = [
            'район', 'област', 'город', 'поселок', 'село', 'деревн', 'улиц',
            'проспект', 'переулок', 'площад', 'микрорайон', 'квартал', 'участок'
        ]
        features['location_terms'] = sum(text.count(term) for term in location_indicators)

        # 7. Numeric Patterns
        features['has_coordinates'] = int(bool(re.search(r'\d+\.\d+', text)))
        features['has_measurements'] = int(bool(re.search(r'\d+\s*(км|м|га|м²|м³)', text)))
        features['has_dates'] = int(bool(re.search(r'\d{1,2}\.\d{1,2}\.\d{4}', text)))

        # 8. Text Complexity
        words = text.split()
        if words:
            word_lengths = [len(word) for word in words]
            features['max_word_length'] = max(word_lengths)
            features['min_word_length'] = min(word_lengths)
            features['word_length_variance'] = np.var(word_lengths)
        else:
            features['max_word_length'] = 0
            features['min_word_length'] = 0
            features['word_length_variance'] = 0

        return pd.DataFrame([features])

# Simple function for other modules to use
def get_meta_prediction(bydoc_text, xg_prediction, bert_prediction, model_path='production_model.joblib', use_agreement_rule=True):
    """
    One-line function to get meta-classifier prediction with agreement rule
    
    Usage in other modules:
        prediction = get_meta_prediction(bydoc_text, xg_pred, bert_pred)
    """
    predictor = MetaClassifierPredictor(model_path)
    return predictor.predict(bydoc_text, xg_prediction, bert_prediction, use_agreement_rule)

def predict_batch(samples, model_path='production_model.joblib', use_agreement_rule=True):
    """
    Predict multiple samples with agreement rule
    
    Args:
        samples: List of tuples [(bydoc1, xg1, bert1), (bydoc2, xg2, bert2), ...]
    
    Returns:
        list: Predictions
    """
    predictor = MetaClassifierPredictor(model_path)
    predictions = []
    
    for i, (bydoc, xg, bert) in enumerate(samples):
        print(f"🔍 Processing sample {i+1}/{len(samples)}...")
        prediction = predictor.predict(bydoc, xg, bert, use_agreement_rule)
        predictions.append(prediction)
        
    return predictions
