# GENESIS - Vehicle Intelligence System

## 📋 Descrição

GENESIS é um sistema avançado de inteligência veicular desenvolvido por **Gabriel Gomes**. O sistema utiliza tecnologias de ponta em visão computacional e inteligência artificial para detectar, analisar e extrair informações de veículos e suas placas em imagens e vídeos.

## 🚀 Funcionalidades

### Detecção e Leitura de Placas
- **Detecção de Veículos**: Identifica carros, motos, ônibus e caminhões usando YOLOv11
- **Leitura de Placas**: Extrai texto das placas usando múltiplos modelos OCR
- **Suporte a Formatos**: Reconhece placas brasileiras no formato antigo (ABC1234) e Mercosul (ABC1D23)
- **Multi-OCR**: Utiliza PaddleOCR e EasyOCR para máxima precisão

### Análise Inteligente de Veículos
- **Identificação de Tipo**: Classifica automaticamente o tipo de veículo
- **Análise com IA**: Usa GPT-4 Vision para identificar:
  - Marca do veículo
  - Modelo
  - Cor predominante
  - Ano estimado
  - Observações adicionais

### Processamento de Mídia
- **Imagens**: Análise completa de imagens estáticas
- **Vídeos**: Processamento frame a frame com otimizações
- **Exportação**: Download de vídeos processados com anotações

## 🛠️ Tecnologias Utilizadas

### Modelos de IA
- **YOLOv11**: Detecção de objetos de última geração da Ultralytics
- **PaddleOCR**: OCR especializado com alta precisão
- **EasyOCR**: OCR multilíngue como backup
- **GPT-4 Vision**: Análise detalhada de veículos via OpenAI API

### Frameworks
- **Streamlit**: Interface web interativa
- **OpenCV**: Processamento de imagens e vídeos
- **PyTorch**: Backend para modelos de deep learning
- **Pandas**: Organização e análise de dados

## 📦 Instalação

### Pré-requisitos
- Python 3.11 ou superior
- pip ou conda para gerenciamento de pacotes
- (Opcional) GPU CUDA para melhor performance

### Passos de Instalação

1. **Clone o repositório**
```bash
git clone https://github.com/seu-usuario/poc_hbr.git
cd poc_hbr
```

2. **Crie um ambiente virtual**
```bash
python -m venv .venv
source .venv/bin/activate  # No Windows: .venv\Scripts\activate
```

3. **Instale as dependências**
```bash
pip install -r requirements.txt
```

4. **Configure a API Key da OpenAI (opcional)**
```bash
export OPENAI_API_KEY="sua-chave-aqui"
```

## 🎮 Como Usar

### Executar a Aplicação
```bash
streamlit run image_analysis_app.py
```

### Interface Principal

1. **Sidebar**
   - Logo Genesis
   - Seleção de tipo de arquivo (Imagem/Vídeo)
   - Upload de arquivos
   - Configuração da API Key OpenAI

2. **Análise de Imagens**
   - Faça upload de uma imagem
   - Ative "Análise com LLM" para detalhes do veículo
   - Clique em "Detectar e Ler Placas"
   - Visualize os resultados com bounding boxes

3. **Análise de Vídeos**
   - Faça upload de um vídeo
   - Configure o frame skip (velocidade vs precisão)
   - Ative "Análise com LLM" se desejar
   - Processe e baixe o vídeo anotado

## 📊 Estrutura do Projeto

```
poc_hbr/
├── image_analysis_app.py    # Aplicação principal
├── genesis_logo.png         # Logo do sistema
├── requirements.txt         # Dependências Python
├── yolo11n.pt              # Modelo YOLOv11
├── data/                   # Arquivos de exemplo
│   ├── traffic.mp4
│   └── output_video.mp4
└── models/                 # Modelos adicionais
    └── license_plate_detector.pt
```

## 🔧 Configurações

### Variáveis de Ambiente
- `OPENAI_API_KEY`: Chave da API OpenAI para análise com GPT-4 Vision

### Parâmetros de Processamento
- **Frame Skip**: Controla quantos frames pular no vídeo (1-30)
- **Confidence Threshold**: Confiança mínima para detecções (padrão: 0.25)
- **OCR Confidence**: Confiança mínima para leitura de texto (padrão: 0.3)

## 📈 Performance

### Otimizações Implementadas
- Cache de modelos carregados
- Processamento seletivo de frames em vídeos
- Múltiplas versões de pré-processamento para OCR
- Detecção em lote quando possível

### Requisitos de Hardware
- **Mínimo**: 4GB RAM, CPU dual-core
- **Recomendado**: 8GB RAM, GPU NVIDIA com CUDA
- **Ideal**: 16GB RAM, GPU RTX 3060 ou superior

## 🎯 Casos de Uso

1. **Segurança e Vigilância**
   - Monitoramento de estacionamentos
   - Controle de acesso veicular
   - Identificação de veículos suspeitos

2. **Gestão de Tráfego**
   - Análise de fluxo veicular
   - Identificação de infrações
   - Estatísticas de tipos de veículos

3. **Aplicações Comerciais**
   - Gestão de frotas
   - Análise de estacionamentos
   - Estudos de mercado automotivo

## 🐛 Troubleshooting

### Problemas Comuns

1. **Erro ao carregar modelos OCR**
   - Verifique a instalação do PaddleOCR e EasyOCR
   - Instale dependências específicas: `pip install paddlepaddle paddleocr easyocr`

2. **GPU não detectada**
   - Verifique instalação do CUDA
   - Instale PyTorch com suporte GPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118`

3. **API OpenAI não funciona**
   - Verifique se a API Key está correta
   - Confirme se tem créditos na conta OpenAI

## 📝 Notas de Desenvolvimento

### Versão Atual: 1.0.0
- Detecção robusta de veículos e placas
- Sistema multi-OCR para máxima precisão
- Integração com GPT-4 Vision
- Interface responsiva com Streamlit

### Próximas Melhorias
- [ ] Suporte a mais formatos de vídeo
- [ ] Banco de dados para histórico 
- [ ] API REST para integração
- [ ] Dashboard de analytics
- [ ] Suporte a placas internacionais

## 👨‍💻 Autor

**Gabriel Gomes**
- Desenvolvedor principal do sistema GENESIS
- Especialista em visão computacional e IA

## 📄 Licença

Este projeto é proprietário e foi desenvolvido por Gabriel Gomes. Todos os direitos reservados.


---

*GENESIS - Vehicle Intelligence System © 2024 Gabriel Gomes*