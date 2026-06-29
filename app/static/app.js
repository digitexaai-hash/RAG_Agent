document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const docList = document.getElementById('doc-list');
    const statDocs = document.getElementById('stat-docs');
    const statChunks = document.getElementById('stat-chunks');
    const btnRefreshDocs = document.getElementById('btn-refresh-docs');
    const chatFeed = document.getElementById('chat-feed');
    const welcomeBanner = document.getElementById('welcome-banner');
    const chatForm = document.getElementById('chat-form');
    const chatInput = document.getElementById('chat-input');
    const btnClearChat = document.getElementById('btn-clear-chat');
    const topKSelect = document.getElementById('top-k-select');
    const toast = document.getElementById('toast');

    // Load initial documents and system stats
    loadDocuments();
    loadSystemStatus();

    // Event Listeners
    btnRefreshDocs.addEventListener('click', () => {
        loadDocuments();
        loadSystemStatus();
        showToast("Knowledge Base refreshed.");
    });

    btnClearChat.addEventListener('click', () => {
        chatFeed.innerHTML = '';
        chatFeed.appendChild(welcomeBanner);
        welcomeBanner.style.display = 'block';
    });

    // Quick prompt buttons
    document.querySelectorAll('.prompt-chip').forEach(chip => {
        chip.addEventListener('click', () => {
            const query = chip.getAttribute('data-query');
            if (query) {
                chatInput.value = query;
                submitQuery(query);
            }
        });
    });

    // File Upload Handlers
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            handleFileUpload(fileInput.files[0]);
        }
    });

    // Chat Submission
    chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const query = chatInput.value.trim();
        if (query) {
            submitQuery(query);
        }
    });

    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            chatForm.dispatchEvent(new Event('submit'));
        }
    });

    // Functions
    async function loadDocuments() {
        try {
            const res = await fetch('/api/documents');
            const data = await res.json();
            renderDocuments(data.documents || []);
        } catch (err) {
            console.error('Error fetching documents:', err);
        }
    }

    async function loadSystemStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            statDocs.textContent = data.total_documents || 0;
            statChunks.textContent = data.total_indexed_chunks || 0;
        } catch (err) {
            console.error('Error fetching status:', err);
        }
    }

    function renderDocuments(documents) {
        if (documents.length === 0) {
            docList.innerHTML = '<div class="empty-state">No documents indexed yet.</div>';
            return;
        }

        docList.innerHTML = documents.map(doc => `
            <div class="doc-item">
                <div class="doc-info">
                    <i class="fa-solid fa-file-lines doc-icon"></i>
                    <div>
                        <div class="doc-name" title="${doc.source}">${doc.source}</div>
                        <div class="doc-chunks">${doc.chunks} vector chunks</div>
                    </div>
                </div>
                <button class="btn-delete" data-filename="${doc.source}" title="Remove Document">
                    <i class="fa-solid fa-trash-can"></i>
                </button>
            </div>
        `).join('');

        // Attach delete handlers
        docList.querySelectorAll('.btn-delete').forEach(btn => {
            btn.addEventListener('click', async (e) => {
                const filename = btn.getAttribute('data-filename');
                if (confirm(`Remove ${filename} from Vector Database?`)) {
                    await deleteDocument(filename);
                }
            });
        });
    }

    async function handleFileUpload(file) {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('chunk_size', document.getElementById('chunk-size-input').value || 600);
        formData.append('overlap', document.getElementById('chunk-overlap-input').value || 100);

        showToast(`Indexing ${file.name}...`);
        try {
            const res = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });
            if (res.ok) {
                const result = await res.json();
                showToast(`Successfully indexed ${result.total_chunks} chunks!`);
                loadDocuments();
                loadSystemStatus();
            } else {
                const error = await res.json();
                showToast(`Error: ${error.detail || 'Upload failed'}`);
            }
        } catch (err) {
            showToast('Failed to connect to backend engine.');
        }
    }

    async function deleteDocument(filename) {
        try {
            const res = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
                method: 'DELETE'
            });
            if (res.ok) {
                showToast(`Removed ${filename}`);
                loadDocuments();
                loadSystemStatus();
            }
        } catch (err) {
            showToast('Failed to delete document');
        }
    }

    async function submitQuery(query) {
        if (welcomeBanner) welcomeBanner.style.display = 'none';

        // Append User Message
        appendMessage(query, 'user');
        chatInput.value = '';

        // Append Bot Thinking Message
        const botLoadingRow = appendLoadingMessage();

        try {
            const topK = parseInt(topKSelect.value) || 4;
            const res = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query, top_k: topK })
            });

            botLoadingRow.remove();

            if (res.ok) {
                const data = await res.json();
                appendBotResponse(data);
            } else {
                appendMessage('Error processing RAG search query.', 'bot');
            }
        } catch (err) {
            botLoadingRow.remove();
            appendMessage('Connection error. Please check backend status.', 'bot');
        }
    }

    function appendMessage(text, sender) {
        const row = document.createElement('div');
        row.className = `message-row ${sender}`;
        
        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.innerHTML = sender === 'user' ? '<i class="fa-solid fa-user"></i>' : '<i class="fa-solid fa-robot"></i>';

        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        bubble.innerHTML = text.replace(/\n/g, '<br>');

        row.appendChild(avatar);
        row.appendChild(bubble);
        chatFeed.appendChild(row);
        chatFeed.scrollTop = chatFeed.scrollHeight;
        return row;
    }

    function appendLoadingMessage() {
        const row = document.createElement('div');
        row.className = 'message-row bot';
        
        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.innerHTML = '<i class="fa-solid fa-robot"></i>';

        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        bubble.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Synthesizing vector context...';

        row.appendChild(avatar);
        row.appendChild(bubble);
        chatFeed.appendChild(row);
        chatFeed.scrollTop = chatFeed.scrollHeight;
        return row;
    }

    function appendBotResponse(data) {
        const row = document.createElement('div');
        row.className = 'message-row bot';
        
        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.innerHTML = '<i class="fa-solid fa-robot"></i>';

        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        
        let html = `<div>${data.answer.replace(/\n/g, '<br>')}</div>`;

        if (data.sources && data.sources.length > 0) {
            html += `
                <div class="citations-box">
                    <div class="citations-title"><i class="fa-solid fa-quote-left"></i> Retrieved Vector Citations</div>
                    <div class="citation-grid">
                        ${data.sources.map(s => `
                            <div class="citation-card">
                                <div class="citation-meta">
                                    <span>${s.source} (Chunk ${s.chunk_index})</span>
                                    <span class="similarity-tag">${(s.similarity * 100).toFixed(1)}% Match</span>
                                </div>
                                <div class="citation-text">"${s.content_snippet}"</div>
                            </div>
                        `).join('')}
                    </div>
                </div>
            `;
        }

        bubble.innerHTML = html;
        row.appendChild(avatar);
        row.appendChild(bubble);
        chatFeed.appendChild(row);
        chatFeed.scrollTop = chatFeed.scrollHeight;
    }

    function showToast(message) {
        toast.textContent = message;
        toast.classList.remove('hidden');
        setTimeout(() => {
            toast.classList.add('hidden');
        }, 3000);
    }
});
