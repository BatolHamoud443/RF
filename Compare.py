# -*- coding: utf-8 -*-
"""
/***************************************************************************
Предсказывает класс функциональной зоны на основе информации о ЗУ
***************************************************************************/
"""
from __future__ import absolute_import
import os.path
import os
import requests
import json
import concurrent.futures
import threading
import traceback
from PyQt5 import QtCore
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import *
from qgis.core import *
from qgis.core import (QgsVectorLayer, QgsField, QgsFeature, QgsGeometry, 
                       QgsProject, QgsVectorFileWriter, QgsCoordinateReferenceSystem)
from PyQt5.QtCore import QVariant, QCoreApplication
from PyQt5.QtWidgets import QInputDialog, QMessageBox

from .template_tools import *

class Fz_predict(object): 
    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        
        # API configuration
        self.api_config = {
            'xg_url': "http://31.130.150.209:8081/predict",
            'bert_url': "http://31.130.150.209:8000/predict", 
            'meta_url': "http://31.130.150.209:8085/predict",
            'batch_size': 30,
            'max_workers': 2,
            'timeout': 60
        }
        
        locale = QSettings().value('locale/userLocale')[0:2]
        locale_path = os.path.join(self.plugin_dir, 'i18n', 'Fz predict_{}.qm'.format(locale))
        if os.path.exists(locale_path):
            self.translator = QTranslator()
            self.translator.load(locale_path)
            QCoreApplication.installTranslator(self.translator)

        self.actions = []
        self.menu = self.tr(u"Fz predict")
        self.first_start = None

    
    def initGui(self):
        icon_path = QIcon(os.path.join(self.plugin_dir, "icon.png"))
        self.icon_action = self.add_action(
            icon_path,
            text=self.tr(u"Fz predict"),
            callback=self.run,
            checkable=False,
            parent=self.iface.mainWindow())

        self.first_start = True

    def warning_message(self, err_text):
        QMessageBox.warning(
            self.iface.mainWindow(),
            "Warning", 
            err_text
        )
    
    def add_action(
        self,
        icon_path,
        text,
        callback,
        enabled_flag=True,
        checkable=False,
        add_to_menu=False,
        add_to_toolbar=True,
        status_tip=None,
        whats_this=None,
        parent=None):

        icon = QIcon(icon_path)
        action = QAction(icon, text, parent)
        action.triggered.connect(callback)
        action.setEnabled(enabled_flag)
        action.setCheckable(checkable)

        if status_tip is not None:
            action.setStatusTip(status_tip)

        if whats_this is not None:
            action.setWhatsThis(whats_this)

        if add_to_toolbar:
            self.iface.addToolBarIcon(action)

        if add_to_menu:
            self.iface.addPluginToMenu(
                self.menu,
                action)

        self.actions.append(action)
        return action
    

    def unload(self):
        for action in self.actions:
            self.iface.removeToolBarIcon(action)


    def tr(self, text):
        return QCoreApplication.translate("Fz predict", text)

    def test_apis(self):
        """Test all APIs before processing"""
        print("=== TESTING APIs ===")
        
        test_text = "сельскохозяйственный участок для фермерского хозяйства"
        results = {}
        
        # Test XG API
        try:
            response = requests.post(
                self.api_config['xg_url'],
                json={"inputs": [{"id": "test", "bydoc": test_text}]},
                timeout=10
            )
            if response.status_code == 200:
                results['xg'] = {'status': 'OK', 'response': response.json()}
                print("✅ XG API: OK")
            else:
                results['xg'] = {'status': 'ERROR', 'error': f"Status {response.status_code}"}
                print("❌ XG API: Failed")
        except Exception as e:
            results['xg'] = {'status': 'ERROR', 'error': str(e)}
            print(f"❌ XG API: {e}")
        
        # Test BERT API with CORRECT format
        try:
            response = requests.post(
                self.api_config['bert_url'],
                json={"inputs": [{"id": "test", "bydoc": test_text}]},
                timeout=10
            )
            if response.status_code == 200:
                bert_response = response.json()
                results['bert'] = {'status': 'OK', 'response': bert_response}
                print("✅ BERT API: OK")
                print(f"BERT Response: {bert_response}")
            else:
                results['bert'] = {'status': 'ERROR', 'error': f"Status {response.status_code}"}
                print("❌ BERT API: Failed")
        except Exception as e:
            results['bert'] = {'status': 'ERROR', 'error': str(e)}
            print(f"❌ BERT API: {e}")
        
        # Test Meta-classifier API
        try:
            response = requests.post(
                self.api_config['meta_url'],
                json={
                    "bydoc_text": test_text,
                    "xg_prediction": "test_xg",
                    "bert_prediction": "test_bert"
                },
                timeout=10
            )
            if response.status_code == 200:
                results['meta'] = {'status': 'OK', 'response': response.json()}
                print("✅ Meta-classifier API: OK")
            else:
                results['meta'] = {'status': 'ERROR', 'error': f"Status {response.status_code}"}
                print("❌ Meta-classifier API: Failed")
        except Exception as e:
            results['meta'] = {'status': 'ERROR', 'error': str(e)}
            print(f"❌ Meta-classifier API: {e}")
        
        return results

    def get_xg_predictions(self, inputs_batch, batch_index, print_lock):
        """Get batch predictions from XG model"""
        try:
            with print_lock:
                print(f"Батч {batch_index}: Запрос XG для {len(inputs_batch)} объектов")
            
            response = requests.post(
                self.api_config['xg_url'],
                json={"inputs": inputs_batch},
                timeout=self.api_config['timeout']
            )
            response.raise_for_status()
            data = response.json()
            
            predictions = {}
            if "predictions" in data:
                for pred in data["predictions"]:
                    predictions[pred["id"]] = pred.get("vri_name_m", "")
            
            with print_lock:
                success_count = sum(1 for p in predictions.values() if p)
                print(f"Батч {batch_index}: XG успешно - {success_count}/{len(inputs_batch)}")
            
            return predictions
            
        except Exception as e:
            with print_lock:
                print(f"Батч {batch_index}: Ошибка XG - {e}")
            return {}

    def get_bert_predictions(self, inputs_batch, batch_index, print_lock):
        """Get batch predictions from BERT model"""
        try:
            with print_lock:
                print(f"Батч {batch_index}: Запрос BERT для {len(inputs_batch)} объектов")
            
            response = requests.post(
                self.api_config['bert_url'],
                json={"inputs": inputs_batch},
                timeout=self.api_config['timeout']
            )
            response.raise_for_status()
            data = response.json()
            
            predictions = {}
            if "predictions" in data:
                for pred in data["predictions"]:
                    # Extract prediction - adjust field name if needed
                    prediction = pred.get("vri_name_m") or pred.get("prediction") or pred.get("vri_name") or ""
                    predictions[pred["id"]] = prediction
            
            with print_lock:
                success_count = sum(1 for p in predictions.values() if p)
                print(f"Батч {batch_index}: BERT успешно - {success_count}/{len(inputs_batch)}")
                if success_count > 0:
                    print(f"BERT predictions sample: {list(predictions.values())[:3]}")
            
            return predictions
            
        except Exception as e:
            with print_lock:
                print(f"Батч {batch_index}: Ошибка BERT - {e}")
            return {}

    def get_meta_predictions(self, batch_data, xg_preds, bert_preds, batch_index, print_lock):
        """Get final predictions from meta-classifier"""
        def predict_single(feature_id, bydoc_text, xg_pred, bert_pred):
            try:
                response = requests.post(
                    self.api_config['meta_url'],
                    json={
                        "bydoc_text": bydoc_text,
                        "xg_prediction": xg_pred,
                        "bert_prediction": bert_pred
                    },
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                return feature_id, data.get("final_prediction", "")
                
            except Exception as e:
                return feature_id, ""
        
        try:
            with print_lock:
                print(f"Батч {batch_index}: Запрос Meta для {len(batch_data['inputs'])} объектов")
            
            predictions = {}
            tasks = []
            
            # Prepare tasks
            for input_item in batch_data["inputs"]:
                feature_id = input_item["id"]
                xg_pred = xg_preds.get(feature_id, "")
                bert_pred = bert_preds.get(feature_id, "")
                tasks.append((feature_id, input_item["bydoc"], xg_pred, bert_pred))
            
            # Process meta predictions
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                futures = []
                for task in tasks:
                    future = executor.submit(predict_single, *task)
                    futures.append(future)
                
                for future in concurrent.futures.as_completed(futures):
                    feature_id, final_pred = future.result()
                    predictions[feature_id] = {
                        'final': final_pred,
                        'xg': xg_preds.get(feature_id, ""),
                        'bert': bert_preds.get(feature_id, "")
                    }
            
            with print_lock:
                success_count = sum(1 for p in predictions.values() if p['final'])
                print(f"Батч {batch_index}: Meta успешно - {success_count}/{len(tasks)}")
            
            return predictions
            
        except Exception as e:
            with print_lock:
                print(f"Батч {batch_index}: Ошибка Meta - {e}")
            return {}

    def process_batch(self, batch_data, batch_index, print_lock):
        """Process a single batch through all models"""
        try:
            with print_lock:
                print(f"=== Обработка батча {batch_index} ({len(batch_data['inputs'])} объектов) ===")
            
            # Step 1: Get XG predictions
            xg_predictions = self.get_xg_predictions(batch_data["inputs"], batch_index, print_lock)
            
            # Step 2: Get BERT predictions
            bert_predictions = self.get_bert_predictions(batch_data["inputs"], batch_index, print_lock)
            
            # Step 3: Get final meta-classifier predictions
            final_predictions = self.get_meta_predictions(batch_data, xg_predictions, bert_predictions, batch_index, print_lock)
            
            with print_lock:
                print(f"=== Батч {batch_index} завершен ===")
            
            return {
                'success': True,
                'predictions': final_predictions,
                'features_data': batch_data['features_data']
            }
            
        except Exception as e:
            with print_lock:
                print(f"=== Батч {batch_index} ошибка: {e} ===")
            return {
                'success': False,
                'error': str(e),
                'features_data': batch_data['features_data']
            }

    def run(self):
    
    	try:
    	    json_path = os.path.join(self.plugin_dir, 'label_info_dict.json')
    	    with open(json_path, 'r', encoding='utf-8') as f:
                label_info_dict = json.load(f)
            print(f"Loaded label mapping with {len(label_info_dict)} entries")
        except Exception as e:
            print(f"Error loading label mapping: {e}")
            label_info_dict = {}
            
            
        """Основной метод выполнения плагина"""
        def convert_qvariant(value):
            if value is None:
                return None
            if isinstance(value, QVariant):
                if value.isNull():
                    return None
                return value.value()
            return value

        def find_field_by_aliases(layer, aliases):
            layer_fields = [f.name() for f in layer.fields()]
            layer_fields_lower = [f.lower() for f in layer_fields]
            
            for alias in aliases:
                alias_lower = alias.lower()
                if alias_lower in layer_fields_lower:
                    index = layer_fields_lower.index(alias_lower)
                    return layer_fields[index]
            return None

        try:
            # Выбор слоя
            layers = QgsProject.instance().mapLayers().values()
            vector_layers = [layer for layer in layers if isinstance(layer, QgsVectorLayer)]
            
            if not vector_layers:
                self.warning_message("В проекте нет векторных слоев!")
                return
            
            layer_names = [layer.name() for layer in vector_layers]
            selected_layer_name, ok = QInputDialog.getItem(
                None, "Выбор исходного слоя", "Выберите слой с участками:",
                layer_names, 0, False
            )
            
            if not ok or not selected_layer_name:
                return
                
            source_layer = QgsProject.instance().mapLayersByName(selected_layer_name)[0]

            # Поиск полей
            bydoc_aliases = ['ByDoc', 'bydoc', 'BYDOC', 'by_doc', 'BY_DOC']
            kn_aliases = ['Fed_KN', 'КН', 'cn', 'CN', 'CadastralNumber', 'cadastralnumber', 'fed_kn', 'FED_KN']
            
            bydoc_field = find_field_by_aliases(source_layer, bydoc_aliases)
            kn_field = find_field_by_aliases(source_layer, kn_aliases)
            
            if not bydoc_field or not kn_field:
                self.warning_message("Не найдены необходимые поля (ByDoc и КН)")
                return
            
            print(f"Найдены поля: ByDoc='{bydoc_field}', КН='{kn_field}'")

            # Тестирование API
            api_results = self.test_apis()
            
            if api_results['bert']['status'] != 'OK':
                self.warning_message(
                    "BERT API не работает!\n"
                    "Проверьте подключение к http://31.130.150.209:8000\n"
                    "Будут использоваться только предсказания XG модели"
                )
                # We'll continue but BERT predictions will be empty

            # Создание выходного слоя
            crs = source_layer.crs().authid()
            geometry_type = source_layer.geometryType()
            geom_type = "Point" if geometry_type == 0 else "LineString" if geometry_type == 1 else "Polygon"
            
            new_layer = QgsVectorLayer(f"{geom_type}?crs={crs}", "ФЗ предикт (мета-классификатор)", "memory")
            provider = new_layer.dataProvider()
            
            fields = [
                QgsField("КН", QVariant.String),
                QgsField("ByDoc", QVariant.String),
                QgsField("vri_name_final", QVariant.String),
                QgsField("vri_name_xg", QVariant.String),
                QgsField("vri_name_bert", QVariant.String),
                QgsField("vri_code", QVariant.String),      # NEW
                QgsField("classid", QVariant.String),       # NEW
                QgsField("status", QVariant.Int)
            ]
            provider.addAttributes(fields)
            new_layer.updateFields()

            # Подготовка данных
            all_features = list(source_layer.getFeatures())
            batches = []
            empty_bydoc_features = []
            current_batch_inputs = []
            current_batch_features = []
            
            for feature in all_features:
                bydoc_value = convert_qvariant(feature[bydoc_field])
                fed_kn_value = convert_qvariant(feature[kn_field])
                
                if bydoc_value and str(bydoc_value).strip():
                    current_batch_inputs.append({
                        "id": str(feature.id()),
                        "bydoc": str(bydoc_value).strip()
                    })
                    current_batch_features.append({
                        "id": str(feature.id()),
                        "geometry": feature.geometry(),
                        "fed_kn": fed_kn_value,
                        "bydoc": str(bydoc_value).strip()
                    })
                    
                    if len(current_batch_inputs) >= self.api_config['batch_size']:
                        batches.append({
                            "inputs": current_batch_inputs,
                            "features_data": current_batch_features
                        })
                        current_batch_inputs = []
                        current_batch_features = []
                else:
                    empty_bydoc_features.append({
                        "id": str(feature.id()),
                        "geometry": feature.geometry(),
                        "fed_kn": fed_kn_value,
                        "bydoc": ""
                    })
            
            if current_batch_inputs:
                batches.append({
                    "inputs": current_batch_inputs, 
                    "features_data": current_batch_features
                })

            print(f"Подготовлено: {len(batches)} батчей, {len(empty_bydoc_features)} пустых объектов")

            # Обработка батчей
            print_lock = threading.Lock()
            all_new_features = []
            processed_batches = 0
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.api_config['max_workers']) as executor:
                future_to_batch = {
                    executor.submit(self.process_batch, batch, i+1, print_lock): i+1 
                    for i, batch in enumerate(batches)
                }
                
                for future in concurrent.futures.as_completed(future_to_batch):
                    batch_index = future_to_batch[future]
                    try:
                        result = future.result()
                        processed_batches += 1
                        
                        if result['success']:
                            for feature_data in result['features_data']:
                                new_feature = QgsFeature()
                                new_feature.setGeometry(feature_data["geometry"])
                                
                                prediction = result['predictions'].get(feature_data["id"], {})
                                final_prediction = prediction.get('final', '')
    				 mapping = label_info_dict.get(final_prediction, {})
                                
                                attributes = [
                                    feature_data["fed_kn"],
                                    feature_data["bydoc"], 
                                    prediction.get('final', ''),
                                    prediction.get('xg', ''),
                                    prediction.get('bert', ''),
                                    mapping.get('vri_code', ''),    # NEW
                                    mapping.get('classid', ''), 
                                    1 if prediction.get('final') else 0
                                ]
                                new_feature.setAttributes(attributes)
                                all_new_features.append(new_feature)
                            
                            with print_lock:
                                print(f"✅ Батч {batch_index} обработан ({processed_batches}/{len(batches)})")
                        else:
                            with print_lock:
                                print(f"❌ Батч {batch_index} с ошибкой: {result['error']}")
                            
                            for feature_data in result['features_data']:
                                new_feature = QgsFeature()
                                new_feature.setGeometry(feature_data["geometry"])
                                attributes = [
                                    feature_data["fed_kn"],
                                    feature_data["bydoc"],
                                    "ERROR", "", "", 0
                                ]
                                new_feature.setAttributes(attributes)
                                all_new_features.append(new_feature)
                                
                    except Exception as e:
                        with print_lock:
                            print(f"❌ Батч {batch_index} исключение: {e}")
                        processed_batches += 1

            # Добавление пустых объектов
            for feature_data in empty_bydoc_features:
                new_feature = QgsFeature()
                new_feature.setGeometry(feature_data["geometry"])
                attributes = [feature_data["fed_kn"], feature_data["bydoc"], "", "", "", 1]
                new_feature.setAttributes(attributes)
                all_new_features.append(new_feature)

            # Сохранение результатов
            if all_new_features:
                provider.addFeatures(all_new_features)
                new_layer.updateExtents()
            
            QgsProject.instance().addMapLayer(new_layer)

            # Загрузка стиля
            style_path = "\\\\147.45.150.83\\Shared\\FunctionalZone.qml"
            if os.path.exists(style_path):
                try:
                    new_layer.loadNamedStyle(style_path)
                    new_layer.triggerRepaint()
                    iface.mapCanvas().refresh()
                except Exception as e:
                    print(f"Ошибка загрузки стиля: {e}")

            # Статистика
            total = len(all_new_features)
            successful = sum(1 for f in all_new_features if f["vri_name_final"] and f["vri_name_final"] != "ERROR")
            
            QMessageBox.information(
                self.iface.mainWindow(), 
                "Готово", 
                f"Обработка завершена!\n"
                f"Объектов: {total}\n"
                f"Успешных предсказаний: {successful}\n"
                f"BERT API: {'Работает' if api_results['bert']['status'] == 'OK' else 'Не работает'}"
            )
            
        except Exception as e:
            self.warning_message(f"Ошибка выполнения: {str(e)}")
            print(f"Ошибка: {traceback.format_exc()}")
