$(document).ready(function() {
    // 加载知识库列表
    loadKnowledgeList();

    // 上传按钮点击事件
    $('#upload-btn').click(function() {
        const fileInput = $('#file-upload')[0];
        const name = $('#resource-name').val().trim();

        if (!name) {
            alert('请输入文件详情');
            return;
        }

        if (fileInput.files.length === 0) {
            alert('请选择文件');
            return;
        }

        const file = fileInput.files[0];
        const fileName = file.name;
        const fileExtension = fileName.split('.').pop().toLowerCase();
        let type;

        // 根据扩展名判断文件类型
        switch (fileExtension) {
            case 'txt':
                type = 'text';
                break;
            case 'pdf':
                type = 'pdf';
                break;
            case 'docx':
                type = 'docx';
                break;
            default:
                alert('不支持的文件类型');
                return;
        }

        uploadFile(name, type, file);
    });
});

// 加载知识库列表
function loadKnowledgeList() {
    $.get('/api/knowledge/list', function(data) {
        if (data.success && data.data.length > 0) {
            $('#empty-state').hide();
            $('#knowledge-table-container').show();
            
            let html = '';
            data.data.forEach((item) => {
                // 修正文件类型显示逻辑
                let typeText;
                if (item.type === 'text') {
                    typeText = '文本文件';
                } else if (item.type === 'pdf') {
                    typeText = 'PDF 文件';
                } else if (item.type === 'docx') {
                    typeText = 'Word 文件';
                } else {
                    typeText = item.type;
                }
                html += `
                <tr>
                    <td>${item.id}</td>
                    <td>${item.name}</td>
                    <td>${typeText}</td>
                    <td>${item.SM}</td>
                    <td>
                        <button class="action-btn download-btn" onclick="downloadResource('${encodeURIComponent(item.name)}')">
                            <i class="fa fa-download" aria-hidden="true"></i> 下载
                        </button>
                        <!-- 删除按钮代码暂不修改，仅作占位 -->
                        <button class="action-btn delete-btn" onclick="deleteResource('${item.name}')">
                            <i class="fa fa-trash" aria-hidden="true"></i> 删除
                        </button>
                    </td>
                </tr>
                `;
            });
            $('#knowledge-list').html(html);
        } else {
            $('#knowledge-table-container').hide();
            $('#empty-state').show();
        }
    }).fail(function() {
        alert('加载知识库列表失败');
    });
}

// 上传文件
function uploadFile(name, type, file) {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('name', name);
    formData.append('type', type);

    $.ajax({
        url: '/api/knowledge/upload/file',
        type: 'POST',
        data: formData,
        contentType: false,
        processData: false,
        success: function(data) {
            if (data.success) {
                alert('上传成功');
                loadKnowledgeList();
                // 重置表单
                $('#file-upload').val('');
                $('#resource-name').val('');
            } else {
                alert('上传失败: ' + (data.message || '未知错误'));
            }
        },
        error: function(xhr) {
            // 尝试解析服务器返回的JSON错误信息
            try {
                var errorData = JSON.parse(xhr.responseText);
                alert('上传失败: ' + errorData.message);
            } catch (e) {
                // 如果解析失败，就显示一个通用错误
                alert('上传失败，请重试');
            }
        }
    });
}



// 下载资源
function downloadResource(id) {
    window.location.href = `/api/knowledge/download/${id}`;
}

// ... 已有代码 ...

// 删除资源
function deleteResource(filename) {
    if (confirm('确定要删除这个资源吗？')) {
        $.ajax({
            url: `/api/knowledge/delete/${encodeURIComponent(filename)}`,
            type: 'DELETE',
            success: function(data) {
                if (data.success) {
                    alert('删除成功');
                    loadKnowledgeList();
                } else {
                    alert('删除失败: ' + (data.message || '未知错误'));
                    loadKnowledgeList();
                }
            },
            error: function() {
                alert('删除失败，请重试');
                loadKnowledgeList();
            }
        });
    }
}
