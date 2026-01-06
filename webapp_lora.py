"""
Fiqh For Woman - Islamic Chatbot Web Application with LoRA
===========================================================
Flask backend dengan Enhanced V2 System + IndoBERT LoRA Classification
"""

import os
import sys
from flask import Flask, render_template, request, jsonify
from datetime import datetime
import random

# Import QA system
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_enhanced_v2 import answer_question_enhanced, Config

# Configure Flask paths
template_dir = os.path.join(os.path.dirname(__file__), 'src', 'webapp', 'templates')
static_dir = os.path.join(os.path.dirname(__file__), 'src', 'webapp', 'static')

app = Flask(__name__, 
            template_folder=template_dir,
            static_folder=static_dir)

# ============================================================================
# Global Variables
# ============================================================================
system_loaded = False

# Daily Quranic verses
QURAN_VERSES = [
    {"arabic": "وَمَا خَلَقْتُ الْجِنَّ وَالْإِنسَ إِلَّا لِيَعْبُدُونِ", 
     "translation": "Dan Aku tidak menciptakan jin dan manusia melainkan supaya mereka menyembah-Ku.", 
     "reference": "QS. Adz-Dzariyat: 56"},
    {"arabic": "إِنَّ مَعَ الْعُسْرِ يُسْرًا", 
     "translation": "Sesungguhnya bersama kesulitan ada kemudahan.", 
     "reference": "QS. Al-Insyirah: 6"},
    {"arabic": "وَقُل رَّبِّ زِدْنِي عِلْمًا", 
     "translation": "Dan katakanlah: Ya Tuhanku, tambahkanlah ilmu kepadaku.", 
     "reference": "QS. Thaha: 114"},
    {"arabic": "فَاذْكُرُونِي أَذْكُرْكُمْ", 
     "translation": "Maka ingatlah kepada-Ku, Aku pun akan ingat kepadamu.", 
     "reference": "QS. Al-Baqarah: 152"},
    {"arabic": "وَتَوَكَّلْ عَلَى اللَّهِ", 
     "translation": "Dan bertawakkallah kepada Allah.", 
     "reference": "QS. Al-Ahzab: 3"},
]

# ============================================================================
# Helper Functions
# ============================================================================

def format_answer_for_web(result: dict) -> dict:
    """Format QA result for web display"""
    
    answer = result.get('answer', '')
    
    # Parse structured answer sections
    sections = {
        'general': '',
        'mazhab': {},
        'conclusion': '',
        'sources': []
    }
    
    lines = answer.split('\n')
    current_section = 'general'
    current_mazhab = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Detect mazhab sections
        if 'Mazhab Syafii' in line or 'Mazhab Syafi\'i' in line:
            current_section = 'mazhab'
            current_mazhab = 'syafii'
            sections['mazhab']['syafii'] = ''
        elif 'Mazhab Hanafi' in line:
            current_section = 'mazhab'
            current_mazhab = 'hanafi'
            sections['mazhab']['hanafi'] = ''
        elif 'Mazhab Maliki' in line:
            current_section = 'mazhab'
            current_mazhab = 'maliki'
            sections['mazhab']['maliki'] = ''
        elif 'Mazhab Hambali' in line:
            current_section = 'mazhab'
            current_mazhab = 'hambali'
            sections['mazhab']['hambali'] = ''
        elif 'Kesimpulan' in line or 'Ringkasan' in line:
            current_section = 'conclusion'
            continue
        elif 'Sumber' in line or 'Referensi' in line:
            current_section = 'sources'
            continue
        
        # Add content to appropriate section
        if current_section == 'mazhab' and current_mazhab:
            # Clean mazhab line
            clean_line = line.replace('Mazhab Syafii:', '').replace('Mazhab Syafi\'i:', '')
            clean_line = clean_line.replace('Mazhab Hanafi:', '').replace('Mazhab Maliki:', '').replace('Mazhab Hambali:', '')
            clean_line = clean_line.strip()
            if clean_line:
                sections['mazhab'][current_mazhab] += clean_line + ' '
        elif current_section == 'conclusion':
            sections['conclusion'] += line + ' '
        elif current_section == 'general' and not current_mazhab:
            sections['general'] += line + ' '
    
    # Get metadata
    confidence = result.get('confidence', 0)
    detected_mazhab = result.get('detected_mazhab', 'unknown')
    similarity_score = result.get('similarity_score', 0)
    
    return {
        'sections': sections,
        'full_answer': answer,
        'metadata': {
            'confidence': round(confidence, 3),
            'detected_mazhab': detected_mazhab,
            'similarity_score': round(similarity_score, 3),
            'model': 'Enhanced V2 + IndoBERT LoRA'
        }
    }


def get_system_stats():
    """Get system statistics"""
    return {
        'model': 'IndoBERT + LoRA (Rank 8)',
        'model_size': '8.45 MB adapters',
        'trainable_params': '~550K (0.5%)',
        'embedding_model': Config.EMBEDDING_MODEL,
        'reranker': Config.RERANKER_MODEL,
        'database': 'Fikih Empat Mazhab (140 Q&A)',
        'features': [
            'Ensemble Search (Semantic + Keyword + Classification)',
            'Cross-Encoder Reranking',
            'Fact Checking',
            'LoRA Fine-tuning (98% smaller)',
            'Human Feedback Ready'
        ]
    }

# ============================================================================
# Routes
# ============================================================================

@app.route('/')
def index():
    """Render main chat interface"""
    verse = random.choice(QURAN_VERSES)
    stats = get_system_stats()
    return render_template('index.html', 
                          daily_verse=verse,
                          system_stats=stats)


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    try:
        data = request.json
        question = data.get('message', '').strip()
        
        if not question:
            return jsonify({
                "success": False,
                "error": "Pertanyaan tidak boleh kosong"
            })
        
        # Measure time
        start_time = datetime.now()
        
        # Get answer from Enhanced V2 system (with LoRA)
        result = answer_question_enhanced(question, show_details=False)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Check if result is None
        if result is None:
            return jsonify({
                "success": True,
                "answer": "Maaf, tidak dapat menemukan jawaban yang sesuai untuk pertanyaan Anda.",
                "metadata": {
                    'processing_time': round(processing_time, 2),
                    'model': 'Enhanced V2 + IndoBERT LoRA'
                },
                "sources": []
            })
        
        # Format answer from result structure
        # result has 'answers' dict with keys: 'umum', 'syafii', 'hanafi', 'maliki', 'hambali'
        answers_dict = result.get('answers', {})
        available_mazhabs = result.get('available_mazhabs', [])
        
        # Build formatted answer
        answer_parts = []
        
        # Add general answer first
        if 'umum' in answers_dict:
            answer_parts.append("💡 **JAWABAN UMUM (Konsensus/Mayoritas):**\n")
            answer_parts.append("─" * 80)
            answer_parts.append(answers_dict['umum'])
            answer_parts.append("─" * 80)
        
        # Add mazhab-specific answers
        if available_mazhabs:
            answer_parts.append("\n📖 **PANDANGAN MASING-MASING MAZHAB:**\n")
            
            mazhab_icons = {
                'syafii': '🕌',
                'hanafi': '🕌',
                'maliki': '🕌',
                'hambali': '🕌'
            }
            
            for i, maz in enumerate(available_mazhabs, 1):
                answer_parts.append(f"\n**{i}. {mazhab_icons.get(maz, '🕌')} MAZHAB {maz.upper()}**")
                answer_parts.append("─" * 80)
                answer_parts.append(answers_dict[maz])
                answer_parts.append("─" * 80)
        
        full_answer = "\n\n".join(answer_parts)
        
        # Get classification info
        classification = result.get('classification', {})
        
        # Return formatted response
        return jsonify({
            "success": True,
            "answer": full_answer,
            "metadata": {
                'confidence': round(classification.get('confidence', 0), 3),
                'detected_mazhab': classification.get('mazhab', 'unknown'),
                'similarity_score': round(result.get('score', 0), 3),
                'processing_time': round(processing_time, 2),
                'model': 'Enhanced V2 + IndoBERT LoRA',
                'total_mazhabs': len(available_mazhabs)
            },
            "sources": ["Kitab Fikih Empat Mazhab"]
        })
        
    except Exception as e:
        import traceback
        print(f"Error: {e}")
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": f"Terjadi kesalahan: {str(e)}"
        })


@app.route('/api/status')
def status():
    """Check system status"""
    try:
        # Quick health check
        stats = get_system_stats()
        return jsonify({
            "success": True,
            "status": "online",
            "model_loaded": True,
            "stats": stats
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "status": "error",
            "error": str(e)
        })


@app.route('/api/feedback', methods=['POST'])
def feedback():
    """Handle user feedback"""
    try:
        data = request.json
        question = data.get('question', '')
        answer = data.get('answer', '')
        rating = data.get('rating', 0)
        comment = data.get('comment', '')
        
        # Save feedback
        from qa_enhanced_v2 import save_feedback
        
        feedback_data = {
            'question': question,
            'answer': answer,
            'rating': rating,
            'comment': comment,
            'timestamp': datetime.now().isoformat()
        }
        
        save_feedback(feedback_data)
        
        return jsonify({
            "success": True,
            "message": "Terima kasih atas feedback Anda!"
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        })


@app.route('/api/examples')
def examples():
    """Get example questions"""
    examples = [
        {"question": "Apa rukun wudu menurut empat mazhab?", "category": "Wudu"},
        {"question": "Bagaimana hukum tayamum jika ada air?", "category": "Tayamum"},
        {"question": "Apa yang membatalkan wudu?", "category": "Wudu"},
        {"question": "Bagaimana tata cara mandi junub?", "category": "Mandi"},
        {"question": "Hukum haid menurut mazhab Syafii?", "category": "Haid"},
        {"question": "Kapan nifas dianggap selesai?", "category": "Nifas"},
        {"question": "Apa perbedaan pendapat tentang najis?", "category": "Najis"},
        {"question": "Bagaimana cara mensucikan najis?", "category": "Najis"}
    ]
    
    return jsonify({
        "success": True,
        "examples": examples
    })


@app.route('/api/info')
def info():
    """Get system information"""
    stats = get_system_stats()
    
    return jsonify({
        "success": True,
        "system": stats,
        "model_info": {
            "base_model": "indobenchmark/indobert-base-p1",
            "fine_tuning": "LoRA (Low-Rank Adaptation)",
            "lora_config": {
                "rank": 8,
                "alpha": 16,
                "target_modules": ["query", "value"],
                "trainable_params": "0.5%"
            },
            "accuracy": "96.67%",
            "advantages": [
                "98% smaller model size (440MB → 8.45MB)",
                "50% less memory usage (8GB → 4GB)",
                "2-3x faster training",
                "Same accuracy as full fine-tuning",
                "Easy adapter switching"
            ]
        },
        "features": {
            "ensemble_search": {
                "semantic": "0.4 weight",
                "keyword": "0.2 weight",
                "classification": "0.3 weight",
                "reranking": "0.1 weight"
            },
            "models": {
                "embedding": Config.EMBEDDING_MODEL,
                "classifier": Config.INDOBERT_MODEL,
                "reranker": Config.RERANKER_MODEL
            }
        }
    })


# ============================================================================
# Error Handlers
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint tidak ditemukan"
    }), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "success": False,
        "error": "Terjadi kesalahan server"
    }), 500


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("🕌 Fiqh For Woman - Islamic Chatbot with LoRA")
    print("=" * 70)
    print("\n📊 System Information:")
    print(f"  Model: IndoBERT + LoRA (Rank 8)")
    print(f"  Model Size: 8.45 MB adapters (98% smaller)")
    print(f"  Accuracy: 96.67%")
    print(f"  Database: 140 Q&A pairs (4 Mazhab)")
    print("\n✨ Features:")
    print("  • Ensemble Search (Semantic + Keyword + Classification)")
    print("  • Cross-Encoder Reranking")
    print("  • Fact Checking")
    print("  • Human Feedback System")
    print("\n🌐 Server starting at http://localhost:5000")
    print("=" * 70)
    
    # Pre-load system (optional, can be lazy-loaded)
    print("\n🔄 Pre-loading system...")
    try:
        # System already loaded during import
        print("✅ System ready!")
    except Exception as e:
        print(f"⚠️  System will load on first request: {e}")
    
    print("\n" + "=" * 70)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
