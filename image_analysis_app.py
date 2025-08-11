import streamlit as st
import cv2
import numpy as np
from PIL import Image
import pytesseract
import easyocr
from paddleocr import PaddleOCR
import torch
from ultralytics import YOLO
import re
import io
from collections import Counter
import warnings
import json
import base64
from openai import OpenAI
import os
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Análise de Imagens",
    page_icon="G",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inicializar modelos
@st.cache_resource
def load_yolo_model():
    """Carrega o modelo YOLOv11 para detecção de placas"""
    try:
        # Usar YOLOv11 para detecção de veículos e placas
        model = YOLO('yolo11n.pt')  # YOLOv11 nano para velocidade
        return model
    except Exception as e:
        st.error(f"Erro ao carregar YOLOv11: {str(e)}")
        return None

def get_openai_key():
    """Obtém a chave da OpenAI de forma segura"""
    # Primeiro tentar da session state (prioridade para entrada do usuário)
    if 'openai_api_key' in st.session_state and st.session_state.openai_api_key:
        return st.session_state.openai_api_key
    
    # Depois tentar variável de ambiente
    api_key = os.getenv('OPENAI_API_KEY', '')
    
    return api_key

@st.cache_resource
def load_llm_client(api_key):
    """Carrega cliente do LLM para análise de veículos"""
    try:
        if api_key:
            return OpenAI(api_key=api_key)
    except:
        pass
    return None

@st.cache_resource
def load_ocr_models():
    """Carrega os modelos de OCR"""
    models = {}
    
    try:
        # PaddleOCR - Melhor para placas
        models['paddle'] = PaddleOCR(use_angle_cls=True, lang='en')
    except Exception as e:
        pass
    
    try:
        # EasyOCR - Backup
        models['easy'] = easyocr.Reader(['pt', 'en'], gpu=torch.cuda.is_available())
    except Exception as e:
        pass
    
    return models

# Título principal com estilo
st.markdown(
    """
    <h1 style="text-align: center; color: #1E3A8A; font-size: 36px; margin-bottom: 0;">
        Sistema de Detecção de Placas
    </h1>
    <p style="text-align: center; color: #64748B; font-size: 18px; margin-top: 5px;">
        Sistema Inteligente de Análise Veicular
    </p>
    """,
    unsafe_allow_html=True
)
st.markdown("---")

def load_image(uploaded_file):
    """Carrega e converte a imagem para processamento"""
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        return np.array(image)
    return None

def preprocess_image_for_ocr(image):
    """Preprocessa a imagem para melhorar o OCR"""
    # Múltiplas versões preprocessadas
    processed_versions = []
    
    # Versão 1: Original
    processed_versions.append(('original', image))
    
    # Versão 2: Escala de cinza
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    processed_versions.append(('gray', gray))
    
    # Versão 3: Equalização de histograma
    equalized = cv2.equalizeHist(gray)
    processed_versions.append(('equalized', equalized))
    
    # Versão 4: Binarização adaptativa
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    processed_versions.append(('binary', binary))
    
    # Versão 5: Abertura morfológica
    kernel = np.ones((2,2), np.uint8)
    morph = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    processed_versions.append(('morph', morph))
    
    # Versão 6: Sharpening
    kernel_sharp = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])

    sharpened = cv2.filter2D(gray, -1, kernel_sharp)
    processed_versions.append(('sharp', sharpened))
    
    return processed_versions

def extract_text_with_multiple_ocr(image_crop, verbose=False):
    """Extrai texto usando múltiplos modelos de OCR"""
    ocr_models = load_ocr_models()
    all_results = []
    
    # Preprocessar imagem em múltiplas versões
    processed_versions = preprocess_image_for_ocr(image_crop)
    
    if verbose:
        st.write(f"Testando {len(processed_versions)} versões preprocessadas com {len(ocr_models)} modelos OCR...")
        st.write("---")
    
    # Dicionários para organizar resultados por modelo
    paddle_results = []
    easy_results = []
    
    # Testar cada modelo OCR
    for model_name, ocr_model in ocr_models.items():
        if verbose:
            st.write(f"🤖 **Resultados do {model_name.upper()}:**")
        
        model_results = []
        
        for version_name, processed_img in processed_versions:
            try:
                if model_name == 'paddle':
                    # PaddleOCR
                    result = ocr_model.ocr(processed_img, cls=True)
                    if result and result[0]:
                        for line in result[0]:
                            if len(line) >= 2:
                                bbox, (text, confidence) = line[0], line[1]
                                result_data = {
                                    'text': text,
                                    'confidence': confidence,
                                    'model': f"paddle_{version_name}",
                                    'bbox': bbox,
                                    'version': version_name
                                }
                                all_results.append(result_data)
                                paddle_results.append(result_data)
                                model_results.append(result_data)
                
                elif model_name == 'easy':
                    # EasyOCR
                    if len(processed_img.shape) == 3:
                        # Se for colorida, usar diretamente
                        results = ocr_model.readtext(processed_img)
                    else:
                        # Se for grayscale, converter para RGB
                        rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
                        results = ocr_model.readtext(rgb_img)
                    
                    for (bbox, text, confidence) in results:
                        result_data = {
                            'text': text,
                            'confidence': confidence,
                            'model': f"easy_{version_name}",
                            'bbox': bbox,
                            'version': version_name
                        }
                        all_results.append(result_data)
                        easy_results.append(result_data)
                        model_results.append(result_data)
                        
            except Exception as e:
                if verbose:
                    st.write(f"  Erro em {version_name}: {str(e)[:50]}...")
        
        # Mostrar resultados organizados por modelo se verbose
        if verbose and model_results:
            # Ordenar por confiança (maior primeiro)
            model_results.sort(key=lambda x: x['confidence'], reverse=True)
            
            st.write(f"**Top 5 resultados do {model_name.upper()}:**")
            for i, result in enumerate(model_results[:5]):
                text = result['text']
                confidence = result['confidence']
                version = result['version']
                st.write(f"  {i+1}. **'{text}'** - Confiança: **{confidence:.1%}** (versão: {version})")
            
            if len(model_results) > 5:
                st.write(f"  ... e mais {len(model_results) - 5} resultado(s)")
            
            st.write("---")
        elif verbose:
            st.write(f"  Nenhum texto detectado pelo {model_name.upper()}")
            st.write("---")
    
    # Resumo final se verbose
    if verbose:
        st.write("**Resumo Geral:**")
        st.write(f"- **PaddleOCR**: {len(paddle_results)} resultado(s)")
        st.write(f"- **EasyOCR**: {len(easy_results)} resultado(s)")
        st.write(f"- **Total**: {len(all_results)} resultado(s)")
        
        if paddle_results:
            best_paddle = max(paddle_results, key=lambda x: x['confidence'])
            st.write(f"- **Melhor PaddleOCR**: '{best_paddle['text']}' ({best_paddle['confidence']:.1%})")
        
        if easy_results:
            best_easy = max(easy_results, key=lambda x: x['confidence'])
            st.write(f"- **Melhor EasyOCR**: '{best_easy['text']}' ({best_easy['confidence']:.1%})")
        
        st.write("---")
    
    return all_results

def find_best_license_plate_text(all_ocr_results, verbose=False):
    """Encontra o melhor texto de placa dos resultados de OCR"""
    best_matches = []
    
    # Padrões de placas brasileiras
    patterns = [
        (r'^[A-Z]{3}[0-9]{4}$', 'formato_antigo'),      # ABC1234
        (r'^[A-Z]{3}[0-9][A-Z][0-9]{2}$', 'mercosul'),  # ABC1D23
        (r'^[A-Z]{2,4}[0-9]{3,4}$', 'parcial'),         # Padrões parciais
    ]
    
    for result in all_ocr_results:
        text = result['text']
        confidence = result['confidence']
        model = result['model']
        
        # Limpar texto
        text_clean = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        if len(text_clean) >= 6:
            # Verificar padrões
            for pattern, pattern_type in patterns:
                if re.match(pattern, text_clean):
                    score = confidence
                    
                    # Bonus por tipo de padrão
                    if pattern_type == 'formato_antigo':
                        score += 0.2
                    elif pattern_type == 'mercosul':
                        score += 0.3
                    elif pattern_type == 'parcial':
                        score += 0.1
                    
                    # Bonus por modelo
                    if 'paddle' in model:
                        score += 0.1  # PaddleOCR é melhor para placas
                    
                    best_matches.append({
                        'text': text_clean,
                        'confidence': confidence,
                        'score': score,
                        'pattern_type': pattern_type,
                        'model': model,
                        'original_text': text
                    })
                    
                    if verbose:
                        st.write(f"Padrão {pattern_type}: {text_clean} (score: {score:.2f}, modelo: {model})")
    
    # Ordenar por score e retornar o melhor
    if best_matches:
        best_matches.sort(key=lambda x: x['score'], reverse=True)
        return best_matches[0]
    
    return None

def get_all_detected_texts(all_ocr_results, min_confidence=0.3):
    """Retorna todos os textos detectados pelo OCR, ordenados por confiança"""
    all_texts = []
    
    for result in all_ocr_results:
        text = result['text']
        confidence = result['confidence']
        model = result['model']
        
        # Filtrar por confiança mínima e remover textos muito curtos
        if confidence >= min_confidence and len(text.strip()) >= 2:
            # Limpar texto
            text_clean = text.strip()
            
            # Verificar se já não foi adicionado (evitar duplicatas)
            already_added = False
            for existing in all_texts:
                if existing['text'].upper() == text_clean.upper():
                    # Se já existe, manter o de maior confiança
                    if confidence > existing['confidence']:
                        existing.update({
                            'text': text_clean,
                            'confidence': confidence,
                            'model': model
                        })
                    already_added = True
                    break
            
            if not already_added:
                all_texts.append({
                    'text': text_clean,
                    'confidence': confidence,
                    'model': model
                })
    
    # Ordenar por confiança (maior primeiro)
    all_texts.sort(key=lambda x: x['confidence'], reverse=True)
    
    return all_texts


def analyze_vehicle_with_llm(vehicle_image, vehicle_type="Veículo"):
    """Analisa veículo usando LLM para extrair detalhes"""
    try:
        api_key = get_openai_key()
        client = load_llm_client(api_key)
        if client is None:
            # Se não tiver API key, retornar análise básica
            return {
                "marca": "Não disponível",
                "modelo": "Não disponível",
                "cor": "Não identificado",
                "ano_estimado": "Não disponível",
                "tipo": vehicle_type,
                "confianca": "sem LLM",
                "observacoes": "Configure a API Key da OpenAI no sidebar para análise detalhada"
            }
        
        # Converter imagem para base64
        _, buffer = cv2.imencode('.jpg', vehicle_image)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Prompt para análise
        prompt = f"""Analise esta imagem de {vehicle_type} e retorne APENAS um JSON válido com a seguinte estrutura:
        {{
            "marca": "marca do veículo ou 'Não identificado'",
            "modelo": "modelo do veículo ou 'Não identificado'",
            "cor": "cor predominante do veículo",
            "ano_estimado": "faixa de anos possível (ex: '2015-2020') ou 'Não identificado'",
            "tipo": "tipo do veículo",
            "confianca": "alta/media/baixa",
            "observacoes": "detalhes adicionais relevantes"
        }}
        
        Seja específico mas realista. Se não conseguir identificar com certeza, use 'Não identificado'.
        Retorne APENAS o JSON, sem texto adicional."""
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_base64}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=300,
            temperature=0.3
        )
        
        # Extrair e parsear JSON da resposta
        result_text = response.choices[0].message.content.strip()
        # Limpar possíveis marcações de código
        result_text = result_text.replace('```json', '').replace('```', '').strip()
        
        try:
            vehicle_info = json.loads(result_text)
            vehicle_info['tipo'] = vehicle_type  # Garantir tipo correto
            return vehicle_info
        except json.JSONDecodeError:
            return {
                "marca": "Erro no parsing",
                "modelo": "Erro no parsing",
                "cor": "Não identificado",
                "ano_estimado": "Não identificado",
                "tipo": vehicle_type,
                "confianca": "baixa",
                "observacoes": "Erro ao processar resposta do LLM"
            }
            
    except Exception as e:
        return {
            "marca": "Erro",
            "modelo": "Erro",
            "cor": "Não identificado",
            "ano_estimado": "Não identificado",
            "tipo": vehicle_type,
            "confianca": "baixa",
            "observacoes": f"Erro na análise: {str(e)[:50]}"
        }

def get_vehicle_type(class_id):
    """Mapeia class_id do YOLO para tipo de veículo"""
    vehicle_types = {
        2: 'Carro',
        3: 'Motocicleta',
        5: 'Ônibus',
        7: 'Caminhão'
    }
    return vehicle_types.get(class_id, 'Veículo')

def detect_license_plates_yolo(image, silent=False):
    """Detecta placas e tipos de veículos usando YOLOv11"""
    try:
        # Carregar modelo YOLOv11
        model = load_yolo_model()
        if model is None:
            return []
        
        if not silent:
            st.write("Detectando veículos e placas com YOLOv11...")
        
        # Fazer detecção com confianca mais baixa para capturar mais veículos
        results = model(image, conf=0.25, iou=0.5)
        
        detected_plates = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    if box.cls is not None:
                        class_id = int(box.cls.item())
                        confidence = float(box.conf.item())
                        
                        # Classes de veículos no COCO: car=2, truck=7, bus=5, motorcycle=3
                        if class_id in [2, 3, 5, 7] and confidence > 0.4:
                            # Obter tipo de veículo
                            vehicle_type = get_vehicle_type(class_id)
                            
                            # Extrair coordenadas da bounding box
                            xyxy = box.xyxy[0].cpu().numpy()
                            x1, y1, x2, y2 = map(int, xyxy)
                            
                            # Crop do veículo para busca de placas
                            vehicle_crop = image[y1:y2, x1:x2]
                            
                            if vehicle_crop.size > 0:
                                # Buscar placas na região do veículo
                                plate_regions = find_license_plates_in_vehicle(vehicle_crop)
                                
                                for plate_region in plate_regions:
                                    # Ajustar coordenadas para a imagem original
                                    px1, py1, px2, py2 = plate_region
                                    global_x1 = x1 + px1
                                    global_y1 = y1 + py1
                                    global_x2 = x1 + px2
                                    global_y2 = y1 + py2
                                    
                                    detected_plates.append({
                                        'confidence': confidence * 0.8,
                                        'box': [global_x1, global_y1, global_x2, global_y2],
                                        'vehicle_box': [x1, y1, x2, y2],
                                        'vehicle_type': vehicle_type,
                                        'vehicle_confidence': confidence
                                    })
        
        if not silent:
            if detected_plates:
                st.success(f"{len(detected_plates)} placa(s) estimada(s) com YOLOv11")
            else:
                st.info("Nenhuma placa detectada com YOLOv11")
        
        return detected_plates
        
    except Exception as e:
        st.error(f"Erro na detecção YOLOv11: {str(e)}")
        return []

def find_license_plates_in_vehicle(vehicle_image):
    """Encontra regiões prováveis de placas dentro de um veículo"""
    try:
        h, w = vehicle_image.shape[:2]
        
        # Região inferior do veículo (onde placas geralmente estão)
        bottom_region_start = int(h * 0.6)  # 60% para baixo
        
        # Converter para escala de cinza
        gray = cv2.cvtColor(vehicle_image, cv2.COLOR_RGB2GRAY)
        
        # Focar na região inferior
        gray_bottom = gray[bottom_region_start:, :]
        
        # Aplicar filtros para destacar placas
        blurred = cv2.GaussianBlur(gray_bottom, (3, 3), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        plate_regions = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > (h * w * 0.005):  # Pelo menos 0.5% da área do veículo
                x, y, width, height = cv2.boundingRect(contour)
                aspect_ratio = width / height if height > 0 else 0
                
                # Placas brasileiras têm aspect ratio entre 2.5 e 4.5
                if 2.0 <= aspect_ratio <= 5.0 and area < (h * w * 0.15):
                    # Ajustar coordenadas para o veículo completo
                    y_adjusted = bottom_region_start + y
                    
                    # Expandir um pouco a região
                    margin = 3
                    x1 = max(0, x - margin)
                    y1 = max(0, y_adjusted - margin)
                    x2 = min(w, x + width + margin)
                    y2 = min(h, y_adjusted + height + margin)
                    
                    plate_regions.append((x1, y1, x2, y2))
        
        # Se não encontrou placas, criar uma estimativa na parte inferior
        if not plate_regions:
            # Estimar posição da placa na parte inferior central
            plate_height = int(h * 0.08)  # 8% da altura do veículo
            plate_width = int(w * 0.6)    # 60% da largura do veículo
            
            x1 = (w - plate_width) // 2
            y1 = h - plate_height - 5
            x2 = x1 + plate_width
            y2 = h - 5
            
            plate_regions.append((x1, y1, x2, y2))
        
        return plate_regions
        
    except Exception as e:
        return []

def detect_and_read_license_plates(image, verbose_logs=False, silent=False, analyze_vehicles=False):
    """Detecta e lê placas usando YOLOv11 + OCR + LLM para análise de veículos"""
    # 1. Detectar placas com YOLOv11
    detected_plates = detect_license_plates_yolo(image, silent=silent)
    
    if not detected_plates:
        return image, []
    
    if verbose_logs:
        st.write(f"Iniciando OCR em {len(detected_plates)} placa(s) detectada(s)...")
    
    # 2. Aplicar OCR nas regiões detectadas
    result_img = image.copy()
    plate_data_list = []
    
    # Dicionário para armazenar análises de veículos já processados
    vehicle_analyses = {}
    
    for i, plate_data in enumerate(detected_plates):
        try:
            if verbose_logs:
                st.write(f"Processando placa {i+1}...")
            
            # Extrair região da placa
            x1, y1, x2, y2 = plate_data['box']
            if verbose_logs:
                st.write(f"Coordenadas da placa: ({x1}, {y1}, {x2}, {y2})")
            
            # Validar coordenadas
            h, w = image.shape[:2]
            if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x1 >= x2 or y1 >= y2:
                if verbose_logs and not silent:
                    st.warning(f"Coordenadas inválidas para placa {i+1}")
                continue
                
            plate_crop = image[y1:y2, x1:x2]
            if verbose_logs:
                st.write(f"Tamanho da região extraída: {plate_crop.shape}")
            
            if plate_crop.size > 0 and plate_crop.shape[0] > 10 and plate_crop.shape[1] > 10:
                # Redimensionar se muito pequena
                if plate_crop.shape[0] < 30 or plate_crop.shape[1] < 80:
                    scale_factor = max(30 / plate_crop.shape[0], 80 / plate_crop.shape[1])
                    new_width = int(plate_crop.shape[1] * scale_factor)
                    new_height = int(plate_crop.shape[0] * scale_factor)
                    plate_crop = cv2.resize(plate_crop, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                    if verbose_logs:
                        st.write(f"Redimensionado para: {plate_crop.shape}")
                
                # Aplicar OCR com múltiplos modelos
                try:
                    if verbose_logs:
                        st.write("🤖 Iniciando OCR com múltiplos modelos...")
                    
                    # Extrair texto com múltiplos OCRs
                    all_ocr_results = extract_text_with_multiple_ocr(plate_crop, verbose=verbose_logs)
                    
                    if verbose_logs:
                        st.write(f"Total de {len(all_ocr_results)} resultado(s) de OCR")
                    
                    # Buscar padrão de placa válido
                    best_plate_match = find_best_license_plate_text(all_ocr_results, verbose=verbose_logs)
                    
                    # Pegar todos os textos detectados (não apenas placas)
                    all_texts = get_all_detected_texts(all_ocr_results, min_confidence=0.3)
                    
                    # Preparar dados da placa
                    plate_info = {
                        'bbox': [x1, y1, x2, y2],
                        'vehicle_box': plate_data['vehicle_box'],
                        'vehicle_type': plate_data.get('vehicle_type', 'Veículo'),
                        'all_texts': all_texts,
                        'best_plate': best_plate_match,
                        'ocr_results_count': len(all_ocr_results)
                    }
                    
                    # Análise com LLM se solicitado
                    if analyze_vehicles:
                        vbox_key = tuple(plate_data['vehicle_box'])
                        if vbox_key not in vehicle_analyses:
                            # Extrair imagem do veículo
                            vx1, vy1, vx2, vy2 = plate_data['vehicle_box']
                            vehicle_crop = image[vy1:vy2, vx1:vx2]
                            
                            if not silent:
                                st.info(f"🤖 Analisando veículo {i+1} com LLM...")
                            
                            # Analisar com LLM
                            vehicle_analysis = analyze_vehicle_with_llm(
                                vehicle_crop, 
                                plate_data.get('vehicle_type', 'Veículo')
                            )
                            vehicle_analyses[vbox_key] = vehicle_analysis
                        
                        plate_info['vehicle_analysis'] = vehicle_analyses[vbox_key]
                    
                    # Determinar cor e label
                    if best_plate_match:
                        # Verde para placa válida
                        color = (0, 255, 0)
                        label = f"PLACA: {best_plate_match['text']} ({best_plate_match['confidence']:.2f})"
                        plate_info['type'] = 'placa_valida'
                        if not verbose_logs and not silent:
                            st.success(f"Placa {i+1}: {best_plate_match['text']}")
                    elif all_texts:
                        # Azul para textos detectados (mas não são placas)
                        color = (255, 165, 0)
                        best_text = all_texts[0]  # Melhor texto por confiança
                        label = f"TEXTO: {best_text['text']} ({best_text['confidence']:.2f})"
                        plate_info['type'] = 'texto_detectado'
                        if not verbose_logs and not silent:
                            st.info(f"Placa {i+1}: Texto detectado '{best_text['text']}'")
                    else:
                        # Laranja para nada detectado
                        color = (128, 128, 128)
                        label = f"PLACA: ? ({plate_data['confidence']:.2f})"
                        plate_info['type'] = 'nada_detectado'
                        if not verbose_logs and not silent:
                            st.warning(f"Placa {i+1}: Nenhum texto detectado")
                    
                    plate_data_list.append(plate_info)
                    
                    # Logs detalhados se habilitado
                    if verbose_logs:
                        if best_plate_match:
                            st.success(f"Placa {i+1} lida: {best_plate_match['text']} (score: {best_plate_match['score']:.2f}, modelo: {best_plate_match['model']})")
                        elif all_texts:
                            st.info(f"Placa {i+1}: Textos detectados:")
                            for j, text_data in enumerate(all_texts[:3]):  # Mostrar apenas os 3 melhores
                                st.write(f"  {j+1}. '{text_data['text']}' ({text_data['confidence']:.2f}, {text_data['model']})")
                        else:
                            st.warning(f"Placa {i+1}: Nenhum texto detectado")
                    
                    # Desenhar bounding boxes
                    cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 3)
                    
                    # Desenhar veículo também com tipo
                    vx1, vy1, vx2, vy2 = plate_data['vehicle_box']
                    cv2.rectangle(result_img, (vx1, vy1), (vx2, vy2), (0, 0, 255), 2)
                    vehicle_label = f"{plate_data.get('vehicle_type', 'Veículo')} ({plate_data.get('vehicle_confidence', 0):.1%})"
                    cv2.putText(result_img, vehicle_label, (vx1, vy1-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    
                    # Adicionar texto na imagem
                    cv2.putText(result_img, label, (x1, y1-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                except Exception as ocr_error:
                    if not silent:
                        st.error(f"Erro no OCR da placa {i+1}: {str(ocr_error)}")
                    # Desenhar bounding box mesmo sem OCR
                    cv2.rectangle(result_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(result_img, f"ERRO OCR {i+1}", (x1, y1-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            else:
                if not silent:
                    st.warning(f"Região da placa {i+1} muito pequena ou inválida")
                # Desenhar bounding box com aviso
                cv2.rectangle(result_img, (x1, y1), (x2, y2), (128, 128, 128), 2)
                cv2.putText(result_img, f"PEQUENA {i+1}", (x1, y1-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
        
        except Exception as e:
            if not silent:
                st.error(f"Erro ao processar placa {i+1}: {str(e)}")
    
    return result_img, plate_data_list



def process_video(video_file, frame_skip=5, verbose_logs=False, analyze_vehicles=False):
    """Processa vídeo frame a frame para detectar placas"""
    import tempfile
    import os
    import pandas as pd
    
    # Salvar arquivo temporário
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(video_file.read())
    tfile.close()
    
    # Abrir vídeo
    cap = cv2.VideoCapture(tfile.name)
    
    # Obter informações do vídeo
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30  # Default 30 se não conseguir detectar
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Verificar se as informações são válidas
    if width <= 0 or height <= 0 or total_frames <= 0:
        st.error("Erro ao ler propriedades do vídeo")
        cap.release()
        os.unlink(tfile.name)
        return None, [], set(), pd.DataFrame(), {}
    
    st.info(f"Vídeo detectado: {fps} FPS, {total_frames} frames, {width}x{height}")
    
    # Info inicial
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("FPS", fps)
    with col2:
        st.metric("Total Frames", total_frames)
    with col3:
        st.metric("Resolução", f"{width}x{height}")
    
    # Preparar para salvar vídeo de saída
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    
    # Tentar diferentes codecs para compatibilidade
    codecs_to_try = ['mp4v', 'XVID', 'H264', 'avc1']
    out = None
    
    for codec in codecs_to_try:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            test_out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if test_out.isOpened():
                out = test_out
                st.info(f"Usando codec: {codec}")
                break
            else:
                test_out.release()
        except:
            continue
    
    if out is None:
        # Fallback para codec padrão
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        st.warning("Usando codec padrão (mp4v)")
    
    # Containers para resultados
    all_detections = []
    unique_plates = set()
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    frame_count = 0
    processed_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Processar apenas alguns frames
        if frame_count % frame_skip == 0:
            processed_count += 1
            status_text.text(f"Processando frame {frame_count}/{total_frames}")
            
            # Converter BGR para RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detectar e ler placas (silent=True para não mostrar logs)
            result_img, plate_data_list = detect_and_read_license_plates(
                frame_rgb, 
                verbose_logs=False, 
                silent=True,
                analyze_vehicles=analyze_vehicles and (frame_count == 0 or frame_count % (frame_skip * 10) == 0)
            )
            
            # Garantir que a imagem tenha as dimensões corretas
            if result_img.shape[1] != width or result_img.shape[0] != height:
                result_img = cv2.resize(result_img, (width, height))
            
            # Converter de volta para BGR para salvar
            result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
            
            # Coletar placas únicas
            for plate_data in plate_data_list:
                if plate_data.get('best_plate'):
                    plate_text = plate_data['best_plate']['text']
                    unique_plates.add(plate_text)
                    detection_info = {
                        'frame': frame_count,
                        'time': frame_count / fps,
                        'plate': plate_text,
                        'vehicle_type': plate_data.get('vehicle_type', 'Veículo'),
                        'confidence': plate_data['best_plate']['confidence']
                    }
                    
                    # Adicionar análise do veículo se disponível
                    if 'vehicle_analysis' in plate_data:
                        detection_info['vehicle_analysis'] = plate_data['vehicle_analysis']
                    
                    all_detections.append(detection_info)
            
            # Salvar frame processado
            out.write(result_bgr)
        else:
            # Salvar frame original
            out.write(frame)
        
        frame_count += 1
        progress = frame_count / total_frames
        progress_bar.progress(progress)
    
    # Limpar
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    
    # Verificar se o vídeo foi salvo corretamente
    try:
        test_cap = cv2.VideoCapture(output_path)
        test_frame_count = int(test_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        test_cap.release()
        
        if test_frame_count > 0:
            st.success(f"Vídeo salvo com {test_frame_count} frames")
        else:
            st.warning("Vídeo pode estar corrompido")
    except:
        st.warning("Não foi possível verificar o vídeo")
    
    # Limpar arquivo temporário
    try:
        os.unlink(tfile.name)
    except:
        pass
    
    progress_bar.empty()
    status_text.empty()
    
    # Criar tabela resumo
    if all_detections:
        df_detections = pd.DataFrame(all_detections)
        
        # Agrupar por placa e calcular estatísticas
        summary_data = []
        for plate in unique_plates:
            plate_detections = df_detections[df_detections['plate'] == plate]
            # Pegar o tipo de veículo mais frequente para esta placa
            vehicle_types = plate_detections['vehicle_type'].value_counts()
            most_common_vehicle = vehicle_types.index[0] if not vehicle_types.empty else 'Veículo'
            
            summary_data.append({
                'Placa': plate,
                'Tipo de Veículo': most_common_vehicle,
                'Detecções': len(plate_detections),
                'Primeira Aparição (s)': f"{plate_detections['time'].min():.1f}",
                'Última Aparição (s)': f"{plate_detections['time'].max():.1f}",
                'Confiança Média': f"{plate_detections['confidence'].mean():.1%}",
                'Confiança Máxima': f"{plate_detections['confidence'].max():.1%}"
            })
        
        df_summary = pd.DataFrame(summary_data)
        df_summary = df_summary.sort_values('Detecções', ascending=False)
        
        # Adicionar análises de veículos se disponível
        vehicle_details = {}
        for detection in all_detections:
            if 'vehicle_analysis' in detection:
                plate = detection['plate']
                if plate not in vehicle_details:
                    vehicle_details[plate] = detection['vehicle_analysis']
        
        return output_path, all_detections, unique_plates, df_summary, vehicle_details
    else:
        df_summary = pd.DataFrame()
        vehicle_details = {}
    
    return output_path, all_detections, unique_plates, df_summary, vehicle_details

def analyze_license_plates(image, verbose_logs=False, analyze_vehicles=False):
    """Analisa placas de veículos usando YOLOv11 + OCR + LLM"""
    st.subheader("Detecção e Leitura de Placas")
    
    # Detectar e ler placas
    result_img, plate_data_list = detect_and_read_license_plates(
        image, 
        verbose_logs=verbose_logs,
        analyze_vehicles=analyze_vehicles
    )
    
    if not plate_data_list:
        st.warning("Nenhuma placa detectada.")
        st.info("Tente usar uma imagem com veículos mais visíveis.")
        return result_img, None
    
    # Contar tipos de resultados
    placas_validas = [p for p in plate_data_list if p.get('type') == 'placa_valida']
    textos_detectados = [p for p in plate_data_list if p.get('type') == 'texto_detectado']
    nada_detectado = [p for p in plate_data_list if p.get('type') == 'nada_detectado']
    
    # Mostrar resumo
    st.write(f"**Resumo:** {len(plate_data_list)} região(ões) processada(s)")
    
    if placas_validas:
        st.success(f"**{len(placas_validas)} placa(s) válida(s) identificada(s):**")
        for i, plate_info in enumerate(placas_validas):
            best_plate = plate_info['best_plate']
            text = best_plate['text']
            confidence = best_plate['confidence']
            pattern_type = best_plate['pattern_type']
            
            # Determinar tipo de placa
            if pattern_type == 'formato_antigo':
                plate_type = "Formato Antigo (ABC1234)"
            elif pattern_type == 'mercosul':
                plate_type = "Formato Mercosul (ABC1D23)"
            else:
                plate_type = "Formato Parcial"
            
            vehicle_type = plate_info.get('vehicle_type', 'Veículo')
            
            st.write(f"**Placa {i+1}:** {text}")
            st.write(f"- Tipo de Veículo: {vehicle_type}")
            st.write(f"- Formato da Placa: {plate_type}")
            st.write(f"- Confiança: {confidence:.1%}")
            st.write("---")
    
    if textos_detectados:
        st.info(f"**{len(textos_detectados)} texto(s) detectado(s) (não são placas válidas):**")
        for i, plate_info in enumerate(textos_detectados):
            all_texts = plate_info['all_texts']
            st.write(f"**Região {i+1}:** Textos encontrados:")
            for j, text_data in enumerate(all_texts[:3]):  # Mostrar apenas os 3 melhores
                st.write(f"  • '{text_data['text']}' (confiança: {text_data['confidence']:.1%})")
            if len(all_texts) > 3:
                st.write(f"  ... e mais {len(all_texts) - 3} texto(s)")
            st.write("---")
    
    if nada_detectado:
        st.warning(f"**{len(nada_detectado)} região(ões) sem texto detectado**")
    
    # Preparar resultado
    analysis_results = {
        'total_regions': len(plate_data_list),
        'valid_plates': len(placas_validas),
        'texts_detected': len(textos_detectados),
        'nothing_detected': len(nada_detectado),
        'data': plate_data_list
    }
    
    return result_img, analysis_results




def main():
    # Logo Genesis no sidebar
    try:
        logo = Image.open('genesis_logo.png')
        st.sidebar.image(logo, use_container_width=True)
        st.sidebar.markdown("<br>", unsafe_allow_html=True)  # Espaçamento
    except:
        # Fallback se a imagem não for encontrada
        st.sidebar.markdown(
            """
            <div style="text-align: center; padding: 20px 0; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 10px; margin-bottom: 20px;">
                <h1 style="color: white; font-size: 42px; font-weight: bold; margin: 0; letter-spacing: 3px; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">GENESIS</h1>
                <p style="color: #E0E7FF; font-size: 12px; margin: 5px 0; font-weight: 500; letter-spacing: 1px;">VEHICLE INTELLIGENCE SYSTEM</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    # Sidebar
    st.sidebar.header("Configurações")
    st.sidebar.markdown("---")
    
    # Campo para API Key da OpenAI
    with st.sidebar.expander("Configurar OpenAI API", expanded=False):
        api_key_input = st.text_input(
            "API Key",
            type="password",
            value=st.session_state.get('openai_api_key', ''),
            help="Cole sua chave da OpenAI aqui para análise detalhada de veículos",
            key="api_key_widget"
        )
        
        # Salvar na session state quando mudar
        if api_key_input != st.session_state.get('openai_api_key', ''):
            st.session_state.openai_api_key = api_key_input
            if api_key_input:
                st.success("API Key configurada!")
            else:
                st.info("API Key removida")
        
        # Mostrar status
        if get_openai_key():
            st.success("LLM disponível para análise")
        else:
            st.warning("Configure a API Key para análise com LLM")
            st.markdown("[Obter API Key](https://platform.openai.com/api-keys)")
    
    # Seleção do tipo de arquivo
    file_type = st.sidebar.radio(
        "Tipo de Arquivo",
        ["Imagem", "Vídeo"],
        index=0
    )
    
    # Upload de arquivo baseado na seleção
    if file_type == "Imagem":
        uploaded_file = st.sidebar.file_uploader(
            "Carregar Imagem de Veículo",
            type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
            help="Imagens com veículos e placas visíveis"
        )
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Carregar Vídeo",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Vídeos com veículos em movimento"
        )
    
    if uploaded_file is not None and file_type == "Imagem":
        # Carregar imagem
        image = load_image(uploaded_file)
        
        # Tabs simplificadas
        tab1, tab2 = st.tabs([
            "Detecção de Placas",
            "Imagem Original"
        ])
        
        with tab1:
            st.markdown("### Detecção de Placas com YOLOv11 + Multi-OCR")
            st.markdown("Usando **YOLOv11** para detectar veículos e **múltiplos modelos OCR** (PaddleOCR + EasyOCR) para máxima precisão.")
            
            # Mostrar status dos modelos
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Detecção:**")
                try:
                    yolo_model = load_yolo_model()
                    if yolo_model:
                        device = "GPU" if torch.cuda.is_available() else "CPU"
                        st.success(f"✅ YOLOv11 ({device})")
                    else:
                        st.error("❌ YOLOv11 falhou")
                except Exception as e:
                    st.error(f"❌ YOLOv11: {str(e)[:30]}...")
            
            with col2:
                st.write("**OCR:**")
                try:
                    ocr_models = load_ocr_models()
                    ocr_status = []
                    if 'paddle' in ocr_models:
                        ocr_status.append("PaddleOCR")
                    if 'easy' in ocr_models:
                        ocr_status.append("EasyOCR")
                    if ocr_status:
                        st.success(f"{', '.join(ocr_status)}")
                    else:
                        st.error("Nenhum OCR disponível")
                except Exception as e:
                    st.error(f"OCR: {str(e)[:30]}...")
            
            # Controle de logs
            col1, col2 = st.columns(2)
            with col1:
                verbose_logs = st.checkbox("Logs detalhados", value=False)
            with col2:
                # Verificar se tem API key
                has_api = bool(get_openai_key())
                if not has_api:
                    st.warning("Configure API Key no sidebar")
                analyze_vehicles = st.checkbox(
                    "🤖 Análise com LLM", 
                    value=False,
                    disabled=not has_api,
                    help="Analisa marca, modelo, cor e ano dos veículos" if has_api else "Configure a API Key da OpenAI no sidebar primeiro"
                )
            
            if st.button("Detectar e Ler Placas", type="primary", use_container_width=True):
                with st.spinner("🤖 Processando com YOLOv11 + OCR..."):
                    result_img, analysis_result = analyze_license_plates(
                        image, 
                        verbose_logs=verbose_logs,
                        analyze_vehicles=analyze_vehicles
                    )
                    
                    if analysis_result:
                        st.image(result_img, caption="Placas Detectadas e Lidas", use_container_width=True)
                        
                        # Mostrar detalhes das placas
                        with st.expander("Detalhes das Placas Detectadas"):
                            st.json(analysis_result)
                        
                        # Mostrar análise de veículos se disponível
                        if analyze_vehicles:
                            vehicle_analyses = [p.get('vehicle_analysis') for p in analysis_result['data'] 
                                              if p and 'vehicle_analysis' in p]
                            if vehicle_analyses:
                                st.subheader("Análise Detalhada dos Veículos")
                                for idx, analysis in enumerate(vehicle_analyses, 1):
                                    with st.expander(f"Veículo {idx}"):
                                        st.json(analysis)
                    else:
                        st.image(result_img, caption="Nenhuma placa detectada", use_container_width=True)
        
        with tab2:
            st.subheader("Imagem Carregada")
            st.image(image, caption="Imagem Original", use_container_width=True)
            
            # Informações da imagem
            st.info(f"Dimensões: {image.shape[1]} x {image.shape[0]} pixels")
        
    
    elif uploaded_file is not None and file_type == "Vídeo":
        # Processar vídeo
        st.subheader("Processamento de Vídeo")
        
        # Configurações de processamento
        col1, col2 = st.columns(2)
        with col1:
            frame_skip = st.slider(
                "Pular frames (velocidade)",
                min_value=1,
                max_value=30,
                value=5,
                help="Processar 1 a cada N frames"
            )
        with col2:
            verbose_logs = st.checkbox("Logs detalhados", value=False)
        
        col3, col4 = st.columns(2)
        with col3:
            # Verificar se tem API key
            has_api = bool(get_openai_key())
            if not has_api:
                st.warning("Configure API Key no sidebar")
            analyze_vehicles = st.checkbox(
                "🤖 Análise com LLM", 
                value=False,
                disabled=not has_api,
                help="Analisa marca, modelo, cor e ano (mais lento)" if has_api else "Configure a API Key da OpenAI no sidebar primeiro"
            )
        
        if st.button("Processar Vídeo", type="primary", use_container_width=True):
            with st.spinner("Processando vídeo..."):
                try:
                    # Processar vídeo
                    output_path, all_detections, unique_plates, df_summary, vehicle_details = process_video(
                        uploaded_file, 
                        frame_skip=frame_skip,
                        verbose_logs=verbose_logs,
                        analyze_vehicles=analyze_vehicles
                    )
                    
                    # Mostrar resultados
                    st.success(f"Vídeo processado com sucesso!")
                    
                    # Estatísticas gerais
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Placas Únicas", len(unique_plates))
                    with col2:
                        st.metric("Total Detecções", len(all_detections))
                    with col3:
                        st.metric("Frames Processados", len(set([d['frame'] for d in all_detections])) if all_detections else 0)
                    
                    # Tabela resumo
                    if not df_summary.empty:
                        st.subheader("Resumo das Placas Detectadas")
                        st.dataframe(df_summary, use_container_width=True, hide_index=True)
                        
                        # Mostrar análises de veículos se disponível
                        if vehicle_details:
                            st.subheader("Análise Detalhada dos Veículos")
                            for plate, details in vehicle_details.items():
                                with st.expander(f"Placa: {plate}"):
                                    st.json(details)
                    else:
                        st.warning("Nenhuma placa foi detectada no vídeo")
                    
                    # Exibir vídeo processado
                    st.subheader("Vídeo Processado")
                    
                    # Verificar se o arquivo foi criado corretamente
                    import os
                    file_size = os.path.getsize(output_path) / (1024*1024)  # MB
                    st.info(f"Arquivo gerado: {file_size:.1f} MB")
                    
                    try:
                        with open(output_path, 'rb') as video_file:
                            video_bytes = video_file.read()
                            
                        if len(video_bytes) > 0:
                            st.video(video_bytes)
                        else:
                            st.error("Arquivo de vídeo está vazio")
                            
                    except Exception as e:
                        st.error(f"Erro ao ler arquivo: {str(e)}")
                        
                        # Tentar mostrar o vídeo usando o caminho diretamente
                        st.info("Tentando exibir por caminho...")
                        try:
                            st.video(output_path)
                        except Exception as e2:
                            st.error(f"Erro alternativo: {str(e2)}")
                    
                    # Download do vídeo processado
                    st.download_button(
                        label="Baixar Vídeo Processado",
                        data=video_bytes,
                        file_name="video_placas_detectadas.mp4",
                        mime="video/mp4"
                    )
                    
                except Exception as e:
                    st.error(f"Erro ao processar vídeo: {str(e)}")
    
    else:
        st.info("👆 Carregue uma imagem ou vídeo na barra lateral para detectar placas")
        
        # Instruções
        st.markdown("""
        ## **Detecção de Placas com Multi-OCR**
        
        ### **Funcionalidades**
        - **YOLOv11**: Detecção avançada de veículos
        - **OCR Multi-modelo**: Máxima precisão na leitura de placas
        - **Processamento Inteligente**: Sistema de pontuação para melhor resultado
        - **Suporte Completo**: Formatos antigo e Mercosul
        
        ---
        
        ## Funcionalidades Disponíveis:
        
        ### **Detecção e Leitura de Placas**
        - Detecta veículos (carros, caminhões, ônibus, motos)
        - Estima localização da placa no veículo  
        - Lê placas brasileiras com múltiplos OCRs
        - Suporta formato antigo (ABC1234) e Mercosul (ABC1D23)
        - Sistema de pontuação para escolher melhor resultado
        - 6 tipos de preprocessamento testados automaticamente
        
        ---
        
        ### **Como Usar:**
        1. **Carregue uma imagem** usando o botão na barra lateral
        2. **Use a aba "Análise Automática"** para detecção simultânea
        3. **Veja todos os tipos detectados** em uma única análise
        4. **Dados OCR extraídos automaticamente** para placas e containers
        
        ### **Sistema Avançado de Detecção**
        """)
    
    # Rodapé no sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div style="text-align: center; padding: 10px; color: #64748B; font-size: 12px;">
            <p style="margin: 5px 0;">Desenvolvido por <strong>Genesis Team</strong></p>
            <p style="margin: 5px 0;">© 2024 - Todos os direitos reservados</p>
            <p style="margin: 10px 0;">
                <span style="color: #10B981;">•</span> YOLOv11 
                <span style="color: #10B981;">•</span> OCR 
                <span style="color: #10B981;">•</span> GPT-4 Vision
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()