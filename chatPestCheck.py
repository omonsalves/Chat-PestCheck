import streamlit as st
import spacy
from textblob import TextBlob
import random
from datetime import datetime
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import os

# ==============================
# Cargar modelo de spaCy
# ==============================
try:
    nlp = spacy.load("es_core_news_sm")
except OSError:
    st.error("⚠️ Por favor instala el modelo de spaCy: python -m spacy download es_core_news_sm")
    st.stop()

# ==============================
# Base de conocimiento mejorada
# ==============================
plagas_info = {
    "mosca blanca": {
        "nombre_cientifico": "Bemisia tabaci",
        "sintomas": ["manchas amarillas", "hojas amarillas", "melaza", "fumagina", "debilita la planta", "moscas blancas", "insectos blancos"],
        "recomendacion": "Revisa el envés de las hojas. Usa trampas amarillas, control biológico (Encarsia formosa) o insecticidas selectivos.",
        "tratamiento_organico": "Aplica jabón potásico o aceite de neem cada 7-10 días.",
        "prevencion": "Mantén el cultivo libre de malezas y usa mallas anti-insectos."
    },
    "caracha": {
        "nombre_cientifico": "Prodiplosis longifila Gagné",
        "sintomas": ["manchas negras", "necrosis", "deformación", "agallas", "puntos negros", "puntitos negros", "puntos oscuros", "necrosis en frutos"],
        "recomendacion": "Elimina material afectado, rota cultivos y aplica control biológico con crisopas.",
        "tratamiento_organico": "Usa extracto de ajo o cebolla como repelente natural.",
        "prevencion": "Evita exceso de nitrógeno y realiza podas sanitarias."
    },
    "minador": {
        "nombre_cientifico": "Liriomyza huidobrensis",
        "sintomas": ["minado de hojas", "puntos necróticos", "debilitamiento", "túneles blancos", "líneas blancas", "senderos en hojas"],
        "recomendacion": "Elimina hojas afectadas y aplica insecticidas específicos.",
        "tratamiento_organico": "Aplica spinosad o bacillus thuringiensis.",
        "prevencion": "Usa trampas cromáticas azules y elimina residuos de cosecha."
    },
    "tizón tardío": {
        "nombre_cientifico": "Phytophthora infestans",
        "sintomas": ["manchas aceitosas", "moho blanco", "marchitamiento", "podredumbre", "manchas oscuras", "moho algodonoso"],
        "recomendacion": "Aplica fungicidas sistémicos y mejora la ventilación.",
        "tratamiento_organico": "Usa bicarbonato de sodio o extracto de cola de caballo.",
        "prevencion": "Evita riego por aspersión y mantén adecuado espaciamiento."
    }
}

# ==============================
# PATRONES DE CONVERSACIÓN MEJORADOS
# ==============================
saludos = [
    "🌱 **¡Hola! Soy PestCheck, tu asistente especializado en plagas de tomate!**\n\nEstoy aquí para ayudarte a identificar y solucionar problemas en tus cultivos. Cuéntame, ¿qué has notado en tus plantas?",
    "🤖 **¡Bienvenido! Soy tu especialista en PLN para diagnóstico de plagas**\n\nAnalizo síntomas usando procesamiento de lenguaje natural. ¿Podrías describir lo que ves en tus plantas de tomate?",
    "🔍 **¡Hola! Detecto que necesitas ayuda con tus cultivos**\n\nSoy PestCheck AI, uso inteligencia artificial para diagnosticar plagas. ¿Qué síntomas observas?"
]

preguntas_sintomas = [
    "\n\nPara darte un diagnóstico preciso, ¿podrías describir:\n• **Color** de las manchas\n• **Parte** de la planta afectada\n• **Forma** de las lesiones\n• **Otros detalles** que notes?",
    "\n\n¿Podrías contarme más detalles? Por ejemplo:\n• ¿Las hojas están amarillas, secas o con manchas?\n• ¿Hay insectos visibles?\n• ¿En qué parte de la planta empezó el problema?",
    "\n\nVoy a analizar esto cuidadosamente. Necesito que me describas:\n• **Síntomas específicos** que ves\n• **Tiempo** que lleva así\n• **Condiciones** del cultivo\n• **Localización** de los daños"
]

respuestas_empatia = {
    "positivo": [
        "¡Excelente! Me alegra saber que estás contento con el progreso. ",
        "¡Qué bien! Es motivador ver avances positivos. ",
        "¡Fantástico! Sigamos manteniendo ese buen trabajo. "
    ],
    "negativo": [
        "Entiendo tu preocupación, las plagas pueden ser frustrantes. ",
        "Lamento escuchar que tienes problemas, pero juntos encontraremos solución. ",
        "Comprendo tu frustración, es normal sentirse así con estos desafíos. "
    ],
    "neutral": [
        "Perfecto, continuemos con el análisis detallado. ",
        "De acuerdo, profundicemos en el diagnóstico. ",
        "Entendido, procedamos con la identificación específica. "
    ]
}

preguntas_seguimiento = [
    "\n\n💡 **¿Te gustaría que profundice en algún aspecto específico?** Puedo explicarte:\n• Tratamientos detallados\n• Medidas preventivas\n• Control biológico\n• Métodos orgánicos",
    "\n\n🔍 **¿Necesitas más información sobre?**\n• Cómo aplicar los tratamientos\n• Periodicidad de las aplicaciones\n• Señales de mejoría\n• Prevención a futuro",
    "\n\n🌿 **¿En qué más puedo ayudarte?**\n• ¿Quieres saber sobre otros síntomas?\n• ¿Necesitas explicación de algún tratamiento?\n• ¿Te interesa métodos preventivos?"
]

# ==============================
# INICIALIZACIÓN MEJORADA DEL ESTADO
# ==============================
if "historial" not in st.session_state:
    st.session_state.historial = []
if "etapa" not in st.session_state:
    st.session_state.etapa = "saludo"
if "plaga_actual" not in st.session_state:
    st.session_state.plaga_actual = None
if "sintomas_usuario" not in st.session_state:
    st.session_state.sintomas_usuario = []
if "contexto_conversacion" not in st.session_state:
    st.session_state.contexto_conversacion = []
    
# Mensaje inicial del bot (solo si no hay historial)
if not st.session_state.historial:
    mensaje_inicial = random.choice(saludos)
    st.session_state.historial.append({"role": "assistant", "content": mensaje_inicial})

# ==============================
# CONFIGURACIÓN MODELO PEQUEÑO - DialoGPT-small
# ==============================
HF_MODEL = "microsoft/DialoGPT-small"

@st.cache_resource
def cargar_modelo_rapido():
    """Carga un modelo pequeño y rápido para chat"""
    try:
        # DialoGPT-small es mucho más pequeño (~300MB vs 800MB)
        generator = pipeline(
            "text-generation",
            model=HF_MODEL,
            tokenizer=HF_MODEL,
            max_length=120,
            temperature=0.7,
            do_sample=True,
            pad_token_id=50256,  # Token de padding para GPT-2
            truncation=True  # Elimina advertencia
        )
        
        return generator
        
    except Exception as e:
        st.error(f"Error cargando el modelo: {e}")
        return None

def generar_respuesta_rapida(contexto, pregunta):
    """Genera respuesta usando modelo pequeño"""
    try:
        generator = cargar_modelo_rapido()
        if generator is None:
            return None
        
        # Prompt optimizado para DialoGPT
        prompt = f"Experto en plagas de tomate. Contexto: {contexto}. Pregunta: {pregunta}. Respuesta breve y práctica:"
        
        result = generator(
            prompt,
            max_length=100,
            temperature=0.7,
            do_sample=True,
            num_return_sequences=1,
            truncation=True
        )
        
        respuesta = result[0]['generated_text']
        
        # Extraer solo la parte nueva
        if prompt in respuesta:
            respuesta = respuesta.split(prompt)[-1].strip()
        
        # Limpiar respuesta
        respuesta = respuesta.split('\n')[0].strip()
        
        return respuesta if len(respuesta) > 15 else None
        
    except Exception as e:
        return None

# ==============================
# FUNCIONES DE NLP MEJORADAS
# ==============================
def analizar_sentimiento(texto):
    """Analiza el sentimiento del texto usando TextBlob"""
    try:
        analysis = TextBlob(texto)
        polaridad = analysis.sentiment.polarity
        
        if polaridad > 0.1:
            return "positivo"
        elif polaridad < -0.1:
            return "negativo"
        else:
            return "neutral"
    except:
        return "neutral"

def extraer_entidades(texto):
    """Extrae entidades relevantes usando spaCy"""
    doc = nlp(texto.lower())
    entidades = {
        "sintomas": [],
        "partes_planta": [],
        "colores": [],
        "condiciones": []
    }
    
    # Palabras clave para categorías
    partes_planta_keywords = ["hoja", "hojas", "tallo", "tallos", "fruto", "frutos", "raíz", "raíces", "planta", "plantas"]
    colores_keywords = ["amarillo", "amarilla", "amarillos", "amarillas", "negro", "negra", "negros", "negras",
                       "blanco", "blanca", "blancos", "blancas", "marrón", "café", "verde"]
    condiciones_keywords = ["seco", "seca", "marchito", "marchita", "pegajoso", "pegajosa", 
                           "deformado", "deformada", "manchado", "manchada", "puntos", "puntitos", "necrosis"]
    
    for token in doc:
        # Verificar síntomas en la base de conocimiento
        for plaga, info in plagas_info.items():
            for sintoma in info["sintomas"]:
                if token.lemma_ in sintoma.lower():
                    entidades["sintomas"].append(token.lemma_)
        
        # Categorizar otras entidades
        if token.lemma_ in partes_planta_keywords:
            entidades["partes_planta"].append(token.lemma_)
        elif token.lemma_ in colores_keywords:
            entidades["colores"].append(token.lemma_)
        elif token.lemma_ in condiciones_keywords:
            entidades["condiciones"].append(token.lemma_)
    
    return entidades

def detectar_plaga(texto):
    """Detección MEJORADA de plagas con sistema de puntuación"""
    texto_lower = texto.lower()
    puntuaciones = {}
    
    for plaga, info in plagas_info.items():
        puntuacion = 0
        
        # Puntos por nombre directo de plaga
        if plaga in texto_lower:
            puntuacion += 3
            
        # Puntos por síntomas específicos
        for sintoma in info["sintomas"]:
            if sintoma in texto_lower:
                puntuacion += 2
            # También buscar palabras individuales del síntoma
            for palabra in sintoma.split():
                if palabra in texto_lower and len(palabra) > 3:
                    puntuacion += 1
        
        # Puntos por palabras clave específicas
        if plaga == "caracha" and any(palabra in texto_lower for palabra in ["puntos negros", "puntitos negros", "manchas negras", "necrosis"]):
            puntuacion += 3
        elif plaga == "mosca blanca" and any(palabra in texto_lower for palabra in ["moscas blancas", "mosquitas blancas", "envés"]):
            puntuacion += 2
        elif plaga == "minador" and any(palabra in texto_lower for palabra in ["túneles", "minado", "senderos"]):
            puntuacion += 2
        elif plaga == "tizón tardío" and any(palabra in texto_lower for palabra in ["moho blanco", "manchas aceitosas", "podredumbre"]):
            puntuacion += 2
            
        if puntuacion > 0:
            puntuaciones[plaga] = puntuacion
    
    # Devolver la plaga con mayor puntuación
    if puntuaciones:
        return max(puntuaciones, key=puntuaciones.get)
    return None

def formatear_texto(texto):
    """Convierte texto entre *asteriscos* a **negrita** para Streamlit"""
    # Reemplazar *texto* por **texto** - SOLUCIÓN CORREGIDA
    texto_formateado = re.sub(r'\*(.*?)\*', r'**\1**', texto)
    # Eliminar dobles asteriscos extra
    texto_formateado = texto_formateado.replace('****', '**')
    return texto_formateado

def generar_respuesta_fluida(plaga, sentimiento, entidades, texto_usuario=""):
    """Genera una respuesta natural y conversacional"""
    
    # Parte de empatía según sentimiento
    respuesta = random.choice(respuestas_empatia[sentimiento])
    
    # Información de la plaga
    info = plagas_info[plaga]
    
    # Personalizar según lo que mencionó el usuario
    if "hoja" in texto_usuario.lower() or "hojas" in texto_usuario.lower():
        respuesta += "Analizando específicamente lo que comentas sobre las hojas, "
    elif "tallo" in texto_usuario.lower():
        respuesta += "Basándome en tu descripción de los tallos, "
    elif "fruto" in texto_usuario.lower() or "tomate" in texto_usuario.lower():
        respuesta += "Considerando lo que mencionas sobre los frutos, "
    else:
        respuesta += "Evaluando los síntomas que describes, "
    
    respuesta += f"el diagnóstico indica que probablemente sea **{plaga.title()}**. "
    
    # Información científica integrada naturalmente
    respuesta += f"Esta plaga (*{info['nombre_cientifico']}*) "
    
    # Síntomas contextualizados
    sintomas_coincidentes = [s for s in info['sintomas'] if any(palabra in s for palabra in entidades["sintomas"])]
    if sintomas_coincidentes:
        if len(sintomas_coincidentes) == 1:
            respuesta += f"se caracteriza principalmente por {sintomas_coincidentes[0]}. "
        else:
            respuesta += f"presenta síntomas como {', '.join(sintomas_coincidentes[:-1])} y {sintomas_coincidentes[-1]}. "
    
    # Recomendación principal
    respuesta += f"\n\n**🛠️ Recomendación principal:** {info['recomendacion']}"
    
    # Tratamiento orgánico
    respuesta += f"\n\n**🌿 Alternativa natural:** {info['tratamiento_organico']}"
    
    # Prevención siempre incluida
    respuesta += f"\n\n**🛡️ Prevención:** {info['prevencion']}"
    
    # Pregunta de seguimiento conversacional
    respuesta += random.choice(preguntas_seguimiento)
    
    return formatear_texto(respuesta)

# ==============================
# FUNCIÓN PRINCIPAL MEJORADA DEL CHATBOT
# ==============================
def procesar_mensaje(texto):
    """Procesa el mensaje con flujo conversacional mejorado"""
    
    # Análisis del texto
    sentimiento = analizar_sentimiento(texto)
    entidades = extraer_entidades(texto)
    texto_lower = texto.lower()
    
    # Estado de la conversación
    etapa_actual = st.session_state.etapa
    
    # DETECCIÓN DE INTENCIONES MEJORADA
    es_despedida = any(palabra in texto_lower for palabra in ["no", "gracias", "listo", "suficiente", "adiós", "chao", "hasta luego", "bye", "no necesito", "no quiero"])
    es_saludo = any(palabra in texto_lower for palabra in ["hola", "buenos días", "buenas tardes", "buenas noches"])
    pregunta_otros_sintomas = any(palabra in texto_lower for palabra in ["otros síntomas", "más síntomas", "qué más síntomas", "síntomas adicionales"])
    pregunta_tratamiento = any(palabra in texto_lower for palabra in ["tratamiento", "aplicar", "usar", "cómo", "cuándo", "tratamientos específicos"])
    pregunta_prevencion = any(palabra in texto_lower for palabra in ["prevención", "prevenir", "evitar", "futuro", "métodos preventivos"])
    
    # Lógica de conversación mejorada
    if etapa_actual == "saludo" or es_saludo:
        st.session_state.etapa = "diagnostico"
        st.session_state.sintomas_usuario = []
        return random.choice(saludos)
    
    elif etapa_actual == "diagnostico":
        # Guardar historial de síntomas
        st.session_state.sintomas_usuario.append(texto)
        
        # DETECCIÓN MEJORADA DE PLAGAS
        plaga_detectada = detectar_plaga(texto)
        
        if plaga_detectada:
            st.session_state.etapa = "profundizar"
            st.session_state.plaga_actual = plaga_detectada
            
            plaga = plaga_detectada
            info = plagas_info[plaga]
            
            # Crear contexto enriquecido
            contexto = f"Plaga: {plaga}. Síntomas reportados: {', '.join(st.session_state.sintomas_usuario)}. Tratamiento base: {info['recomendacion']}"
            pregunta_usuario = f"Usuario describe: {texto}. Historial: {st.session_state.sintomas_usuario}"
            
            # Generar respuesta mejorada
            respuesta_llm = generar_respuesta_rapida(contexto, pregunta_usuario)
            respuesta_base = generar_respuesta_fluida(plaga, sentimiento, entidades, texto)

            if respuesta_llm and len(respuesta_llm) > 25:
                return f"{respuesta_base}\n\n💡 **Análisis IA avanzado:** {respuesta_llm}"
            else:
                return respuesta_base
                
        else:
            # Preguntas más específicas según lo que falta
            if not entidades["colores"]:
                return formatear_texto("Veo que describes los síntomas, pero **¿podrías especificar los colores** de las manchas o cambios que ves? (amarillo, negro, blanco, etc.)")
            elif not entidades["partes_planta"]:
                return formatear_texto("Entiendo los síntomas. **¿En qué parte específica de la planta** los ves? (hojas, tallos, frutos, raíces)")
            else:
                return formatear_texto("Necesito un poco más de detalle. **¿Podrías describir:**\n• ¿Cuándo empezaron los síntomas?\n• ¿Hay insectos visibles?\n• ¿Cómo es el patrón de las manchas?")
    
    elif etapa_actual == "profundizar":
        # Manejo conversacional de seguimiento MEJORADO
        
        if es_despedida:
            return finalizar_conversacion()
            
        elif pregunta_otros_sintomas:
            if hasattr(st.session_state, 'plaga_actual'):
                plaga = st.session_state.plaga_actual
                info = plagas_info[plaga]
                respuesta = f"**🔍 Otros síntomas comunes de {plaga.title()}:**\n\n"
                for sintoma in info["sintomas"]:
                    respuesta += f"• {sintoma}\n"
                respuesta += f"\n**¿Te gustaría saber sobre tratamientos específicos para estos síntomas?**"
                return formatear_texto(respuesta)
        
        elif pregunta_tratamiento:
            if hasattr(st.session_state, 'plaga_actual'):
                plaga = st.session_state.plaga_actual
                info = plagas_info[plaga]
                
                contexto = f"Plaga: {plaga}. Usuario pide detalles. Tratamiento: {info['recomendacion']}. Orgánico: {info['tratamiento_organico']}. Prevención: {info['prevencion']}"
                pregunta = f"Usuario pregunta: {texto}. Dar explicación detallada y práctica"
                
                respuesta_llm = generar_respuesta_rapida(contexto, pregunta)
                
                respuesta_base = f"**🔬 Información detallada sobre {plaga.title()}:**\n\n"
                respuesta_base += f"**🦠 Agente causal:** {info['nombre_cientifico']}\n\n"
                respuesta_base += f"**💊 Control directo:** {info['recomendacion']}\n\n"
                respuesta_base += f"**🌿 Alternativa orgánica:** {info['tratamiento_organico']}\n\n"
                respuesta_base += f"**🛡️ Estrategia preventiva:** {info['prevencion']}\n\n"
                
                if respuesta_llm and len(respuesta_llm) > 25:
                    respuesta_base += f"**💡 Recomendación contextual:** {respuesta_llm}\n\n"
                
                respuesta_base += "**¿En qué aspecto específico necesitas más orientación?**"
                
                st.session_state.etapa = "detalles_tratamiento"
                return formatear_texto(respuesta_base)
        
        elif pregunta_prevencion:
            if hasattr(st.session_state, 'plaga_actual'):
                plaga = st.session_state.plaga_actual
                info = plagas_info[plaga]
                
                respuesta = f"**🛡️ Estrategias de prevención para {plaga.title()}:**\n\n"
                respuesta += f"{info['prevencion']}\n\n"
                respuesta += "**Consejos adicionales:**\n"
                respuesta += "• Monitorea tus plantas regularmente\n"
                respuesta += "• Mantén buen drenaje y aireación\n"
                respuesta += "• Evita exceso de fertilizantes\n"
                respuesta += "• Rota cultivos cada temporada\n\n"
                respuesta += "**¿Te gustaría saber sobre tratamientos específicos?**"
                
                return formatear_texto(respuesta)
        
        else:
            # Si el usuario hace otra pregunta, mantener en profundizar
            return formatear_texto("**Entendido.** ¿Te gustaría que profundice en:\n• **Tratamientos específicos**\n• **Métodos de prevención**\n• **Otros síntomas**\n• **Control orgánico**?")
    
    elif etapa_actual == "detalles_tratamiento":
        if es_despedida:
            return finalizar_conversacion()
        
        # Respuestas específicas y contextuales
        if hasattr(st.session_state, 'plaga_actual'):
            plaga = st.session_state.plaga_actual
            info = plagas_info[plaga]
            
            contexto = f"Plaga: {plaga}. Información completa: {info}. Pregunta específica: {texto}"
            respuesta_llm = generar_respuesta_rapida(contexto, texto)

            if respuesta_llm and len(respuesta_llm) > 25:
                return formatear_texto(f"**Sobre tu consulta:**\n\n{respuesta_llm}\n\n**¿Hay algo más en lo que pueda asistirte?**")
            else:
                return formatear_texto(f"**Para {plaga.title()}**, te recomiendo:\n\n• **Seguir las indicaciones** del tratamiento principal\n• **Monitorear** la evolución cada 3-4 días\n• **Documentar** cambios para ajustar estrategias\n\n**¿Necesitas claridad en algún punto específico?**")
        else:
            st.session_state.etapa = "diagnostico"
            return formatear_texto("Parece que hay un nuevo problema. **¿Podrías describir los síntomas actuales** de tus plantas?")
    
    # Respuesta por defecto más amigable
    return formatear_texto("**🤔 No estoy seguro de entender completamente.** ¿Podrías reformularlo o contarme más específicamente sobre los síntomas de tus plantas?")

def finalizar_conversacion():
    """Función para finalizar la conversación correctamente"""
    st.session_state.etapa = "saludo"
    mensaje_despedida = "**¡Perfecto!** Espero que la información te sea útil. 🌟\n\nRecuerda que puedes consultarme nuevamente si:\n• Aparecen nuevos síntomas\n• Necesitas ajustar tratamientos\n• Quieres prevenir otras plagas\n\n**¡Éxito con tu cultivo!** 🍅"
    
    # Limpiar estado
    if hasattr(st.session_state, 'plaga_actual'):
        del st.session_state.plaga_actual
    if hasattr(st.session_state, 'sintomas_usuario'):
        del st.session_state.sintomas_usuario
        
    return formatear_texto(mensaje_despedida)

# ==============================
# INTERFAZ (MANTIENE TU DISEÑO ORIGINAL)
# ==============================
st.set_page_config(page_title="PestCheck AI", page_icon="🌱", layout="wide")

# CSS personalizado
st.markdown("""
<style>
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: #000000;
        white-space: pre-line;
        word-wrap: break-word;
    }
    .chat-message.user {
        background-color: #E8F5E8;
        border-left: 4px solid #4CAF50;
    }
    .chat-message.assistant {
        background-color: #E3F2FD;
        border-left: 4px solid #2196F3;
    }
    .emergency {
        background-color: #FFEBEE !important;
        border-left: 4px solid #F44336 !important;
    }
    
    .stChatMessage {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar con información
with st.sidebar:
    st.title("🌱 PestCheck AI")
    st.markdown("---")
    st.markdown("**📊 Plagas detectables:**")
    for plaga in plagas_info.keys():
        st.markdown(f"- {plaga.title()}")
    
    st.markdown("---")
    st.markdown("**💡 Consejo rápido:**")
    st.info("Describe los síntomas específicos: colores, formas y ubicación en la planta para un diagnóstico más preciso.")

# Contenido principal
col1, col2 = st.columns([2, 1])

with col1:
    st.title("🤖 PestCheck - Asistente Inteligente de Plagas")
    st.markdown("*Especialista en NLP para diagnóstico de plagas en tomate chonto*")

with col2:
    st.metric("Sesión activa", datetime.now().strftime("%H:%M"))

# Mostrar historial de chat
for i, mensaje in enumerate(st.session_state.historial):
    css_class = "user" if mensaje["role"] == "user" else "assistant"
    
    # Detectar mensajes de emergencia
    if mensaje["role"] == "user" and any(palabra in mensaje["content"].lower() for palabra in ["urgente", "emergencia", "grave", "desesperado"]):
        css_class += " emergency"
    
    with st.chat_message(mensaje["role"]):
        # Usar st.markdown para renderizar negritas correctamente
        st.markdown(f'<div class="chat-message {css_class}">{mensaje["content"]}</div>', 
                   unsafe_allow_html=True)

# Input del usuario
with st.container():
    entrada = st.chat_input("Escribe tu mensaje aquí...")
    
    if entrada:
        # Agregar mensaje del usuario
        st.session_state.historial.append({"role": "user", "content": entrada})
        
        # Procesar y obtener respuesta
        with st.spinner("🔍 Analizando síntomas..."):
            respuesta = procesar_mensaje(entrada)
        
        # Agregar respuesta del asistente
        st.session_state.historial.append({"role": "assistant", "content": respuesta})
        
        # Recargar para mostrar nuevos mensajes
        st.rerun()

# Footer
st.markdown("---")
st.caption("🌿 PestCheck AI v3.0 | Procesamiento de Lenguaje Natural | Análisis de Sentimientos | Conversación Inteligente")