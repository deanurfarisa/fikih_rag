/**
 * Fiqh For Woman - Chat JavaScript
 * Handles chat interactions and API communication
 */

document.addEventListener('DOMContentLoaded', function() {
    // Elements
    const sidebar = document.getElementById('sidebar');
    const sidebarCloseBtn = document.getElementById('sidebarCloseBtn');
    const sidebarToggleBtn = document.getElementById('sidebarToggleBtn');
    const chatMessages = document.getElementById('chatMessages');
    const messageInput = document.getElementById('messageInput');
    const sendBtn = document.getElementById('sendBtn');
    const loadingIndicator = document.getElementById('loadingIndicator');
    const ragToggle = document.getElementById('ragToggle');
    const statusBadge = document.getElementById('statusBadge');
    
    // State
    let isLoading = false;
    
    // ========================================================================
    // Sidebar Toggle
    // ========================================================================
    
    function toggleSidebar() {
        sidebar.classList.toggle('closed');
    }
    
    sidebarCloseBtn.addEventListener('click', toggleSidebar);
    sidebarToggleBtn.addEventListener('click', toggleSidebar);
    
    // Close sidebar on mobile when clicking outside
    document.addEventListener('click', function(e) {
        if (window.innerWidth <= 768) {
            if (!sidebar.contains(e.target) && !sidebarToggleBtn.contains(e.target)) {
                sidebar.classList.add('closed');
            }
        }
    });
    
    // ========================================================================
    // Input Handling
    // ========================================================================
    
    // Auto-resize textarea
    messageInput.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = Math.min(this.scrollHeight, 120) + 'px';
        
        // Enable/disable send button
        sendBtn.disabled = this.value.trim() === '';
    });
    
    // Handle Enter key
    messageInput.addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (!sendBtn.disabled && !isLoading) {
                sendMessage();
            }
        }
    });
    
    // Send button click
    sendBtn.addEventListener('click', function() {
        if (!this.disabled && !isLoading) {
            sendMessage();
        }
    });
    
    // ========================================================================
    // Message Functions
    // ========================================================================
    
    function formatTime() {
        const now = new Date();
        return now.toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' });
    }
    
    function addMessage(content, isUser = false) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'}`;
        
        const avatarContent = isUser 
            ? 'U' 
            : `<svg viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 3c1.66 0 3 1.34 3 3s-1.34 3-3 3-3-1.34-3-3 1.34-3 3-3zm0 14.2c-2.5 0-4.71-1.28-6-3.22.03-1.99 4-3.08 6-3.08 1.99 0 5.97 1.09 6 3.08-1.29 1.94-3.5 3.22-6 3.22z"/>
               </svg>`;
        
        messageDiv.innerHTML = `
            <div class="message-avatar">${avatarContent}</div>
            <div class="message-content">
                <div class="message-bubble">
                    ${formatMessageContent(content)}
                </div>
                <span class="message-time">${formatTime()}</span>
            </div>
        `;
        
        chatMessages.appendChild(messageDiv);
        scrollToBottom();
    }
    
    function formatMessageContent(content) {
        if (!content || content.trim() === '') {
            return '<p>Maaf, tidak ada jawaban tersedia.</p>';
        }
        
        // Convert markdown-like formatting
        let formatted = content
            // Bold text
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            // Horizontal rules
            .replace(/^─+$/gm, '<hr>')
            // Headers (### style)
            .replace(/^### (.*?)$/gm, '<h4>$1</h4>')
            .replace(/^## (.*?)$/gm, '<h3>$1</h3>')
            .replace(/^# (.*?)$/gm, '<h2>$1</h2>')
            // Emoji icons
            .replace(/🕌/g, '<span class="emoji">🕌</span>')
            .replace(/💡/g, '<span class="emoji">💡</span>')
            .replace(/📖/g, '<span class="emoji">📖</span>')
            .replace(/📊/g, '<span class="emoji">📊</span>')
            .replace(/⏱️/g, '<span class="emoji">⏱️</span>')
            .replace(/🎯/g, '<span class="emoji">🎯</span>')
            .replace(/📈/g, '<span class="emoji">📈</span>')
            .replace(/📚/g, '<span class="emoji">📚</span>')
            // Line breaks (preserve paragraphs)
            .split('\n\n')
            .map(para => {
                if (para.trim() === '') return '';
                if (para.includes('<hr>') || para.includes('<h')) return para;
                return `<p>${para.replace(/\n/g, '<br>')}</p>`;
            })
            .join('\n');
        
        // Lists (simple)
        formatted = formatted.replace(/^- (.+)$/gm, '<li>$1</li>');
        formatted = formatted.replace(/^(\d+)\. (.+)$/gm, '<li>$2</li>');
        
        // Wrap lists in ul
        if (formatted.includes('<li>')) {
            formatted = formatted.replace(/(<li>.*?<\/li>\s*)+/gs, '<ul>$&</ul>');
        }
        
        return formatted;
    }
    
    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }
    
    function showLoading() {
        loadingIndicator.style.display = 'flex';
        scrollToBottom();
    }
    
    function hideLoading() {
        loadingIndicator.style.display = 'none';
    }
    
    // ========================================================================
    // API Communication
    // ========================================================================
    
    async function sendMessage() {
        const message = messageInput.value.trim();
        if (!message || isLoading) return;
        
        isLoading = true;
        sendBtn.disabled = true;
        
        // Add user message
        addMessage(message, true);
        
        // Clear input
        messageInput.value = '';
        messageInput.style.height = 'auto';
        
        // Show loading
        showLoading();
        
        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    message: message,
                    use_rag: ragToggle.checked
                })
            });
            
            const data = await response.json();
            
            hideLoading();
            
            if (data.success) {
                let answer = data.answer;
                
                // Add metadata info
                if (data.metadata) {
                    const meta = data.metadata;
                    let metaInfo = '\n\n---\n\n📊 **Informasi:**\n';
                    
                    if (meta.processing_time) {
                        metaInfo += `⏱️ Waktu proses: ${meta.processing_time} detik\n`;
                    }
                    if (meta.confidence) {
                        metaInfo += `🎯 Confidence: ${(meta.confidence * 100).toFixed(1)}%\n`;
                    }
                    if (meta.detected_mazhab && meta.detected_mazhab !== 'unknown') {
                        metaInfo += `🕌 Mazhab terdeteksi: ${meta.detected_mazhab.toUpperCase()}\n`;
                    }
                    if (meta.similarity_score) {
                        metaInfo += `📈 Similarity: ${(meta.similarity_score * 100).toFixed(1)}%\n`;
                    }
                    
                    answer += metaInfo;
                }
                
                // Add sources if available
                if (data.sources && data.sources.length > 0) {
                    answer += `\n📚 **Sumber:** ${data.sources.join(', ')}`;
                }
                
                addMessage(answer, false);
            } else {
                addMessage(`Maaf, terjadi kesalahan: ${data.error}`, false);
            }
        } catch (error) {
            hideLoading();
            addMessage(`Maaf, tidak dapat terhubung ke server. Pastikan server sudah berjalan.\n\nError: ${error.message}`, false);
        }
        
        isLoading = false;
    }
    
    // ========================================================================
    // Status Check
    // ========================================================================
    
    async function checkStatus() {
        try {
            const response = await fetch('/api/status');
            const data = await response.json();
            
            if (data.model_loaded) {
                statusBadge.innerHTML = '<span class="pulse-dot"></span><span>Online</span>';
            } else {
                statusBadge.innerHTML = '<span class="pulse-dot" style="background: #fbbf24;"></span><span>Loading...</span>';
            }
        } catch (error) {
            statusBadge.innerHTML = '<span class="pulse-dot" style="background: #ef4444;"></span><span>Offline</span>';
        }
    }
    
    // Check status periodically
    checkStatus();
    setInterval(checkStatus, 30000);
    
    // ========================================================================
    // Navigation
    // ========================================================================
    
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(item => {
        item.addEventListener('click', function(e) {
            e.preventDefault();
            navItems.forEach(nav => nav.classList.remove('active'));
            this.classList.add('active');
            
            // Handle navigation (for now just visual)
            const page = this.dataset.page;
            if (page !== 'chat') {
                alert(`Halaman "${page}" akan segera tersedia!`);
                navItems[0].classList.add('active');
                this.classList.remove('active');
            }
        });
    });
    
    // ========================================================================
    // Preload model on page load (optional)
    // ========================================================================
    
    // Uncomment to preload model when page loads
    // fetch('/api/preload').catch(() => {});
});
