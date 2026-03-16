$(document).ready(function() {
    // 加载所有资源（文档+视频）
    loadAllResources();

    // 资源类型切换：动态调整文件选择的accept属性
    $('#resource-type').change(function() {
        const fileInput = $('#file-upload')[0];
        const type = $(this).val();
        
        if (type === 'document') {
            fileInput.accept = ".txt,.pdf,.docx";
        } else if (type === 'video') {
            fileInput.accept = ".mp4,.avi,.mov,.mkv,.flv,.wmv,.webm";
        }
    });

    // 上传按钮点击事件
    $('#upload-btn').click(function() {
        const fileInput = $('#file-upload')[0];
        const resourceDesc = $('#resource-name').val().trim();
        const resourceType = $('#resource-type').val();

        // 校验输入
        if (!resourceDesc) {
            alert('请输入资源说明');
            return;
        }

        if (fileInput.files.length === 0) {
            alert('请选择要上传的文件');
            return;
        }

        const file = fileInput.files[0];
        const fileName = file.name;
        const dotIndex = fileName.lastIndexOf('.');
        
        // 校验文件是否有扩展名
        if (dotIndex === -1 || dotIndex === fileName.length - 1) {
            alert('请选择带扩展名的文件（如.mp4、.pdf等）');
            return;
        }

        const fileExtension = fileName.split('.').pop().toLowerCase();

        // 校验文件类型并上传
        if (resourceType === 'document') {
            const docExts = ['txt', 'pdf', 'docx'];
            if (!docExts.includes(fileExtension)) {
                alert('不支持的文档类型，请选择txt、pdf、docx文件');
                return;
            }
            // 上传文档
            uploadDocument(resourceDesc, fileExtension, file);
        } else if (resourceType === 'video') {
            const videoExts = ['mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv', 'webm'];
            if (!videoExts.includes(fileExtension)) {
                alert('不支持的视频类型，请选择mp4、avi、mov、mkv、flv、wmv、webm文件');
                return;
            }
            // 上传视频
            uploadVideo(resourceDesc, file);
        }
    });

    // 视频弹窗关闭按钮
    $('.close-btn').click(function() {
        closeVideoModal();
    });

    // 点击弹窗外区域关闭
    $(window).click(function(event) {
        if ($(event.target).is('#video-modal')) {
            closeVideoModal();
        }
    });
});

/**
 * 关闭视频弹窗
 */
function closeVideoModal() {
    $('#video-modal').hide();
    const videoPlayer = $('#video-player')[0];
    videoPlayer.pause();
    videoPlayer.src = '';
}

/**
 * 加载所有资源（文档+视频）
 */
function loadAllResources() {
    // 先加载文档
    $.get('/api/knowledge/list', function(docData) {
        // 再加载视频
        $.get('/api/knowledge/video/list', function(videoData) {
            let allResources = [];
            let idCounter = 1;
            
            // 处理文档数据
            if (docData.success && docData.data.length > 0) {
                allResources = allResources.concat(
                    docData.data.map(item => ({
                        id: idCounter++,
                        name: item.name,
                        type: item.type,
                        desc: item.SM || '',
                        isVideo: false,
                        videoUrl: ''
                    }))
                );
            }

            // 处理视频数据
            if (videoData.success && videoData.data.length > 0) {
                allResources = allResources.concat(
                    videoData.data.map(item => ({
                        id: idCounter++,
                        name: item.name,
                        type: 'video',
                        desc: item.desc || '',
                        isVideo: true,
                        videoUrl: item.url
                    }))
                );
            }

            // 渲染列表
            renderResourceList(allResources);
        }).fail(function() {
            // 视频接口失败，只渲染文档
            renderResourceList(docData.success ? docData.data.map((item, idx) => ({
                id: idx + 1,
                name: item.name,
                type: item.type,
                desc: item.SM || '',
                isVideo: false,
                videoUrl: ''
            })) : []);
            console.error('加载视频列表失败');
        });
    }).fail(function() {
        // 文档接口失败，加载视频
        $.get('/api/knowledge/video/list', function(videoData) {
            renderResourceList(videoData.success ? videoData.data.map((item, idx) => ({
                id: idx + 1,
                name: item.name,
                type: 'video',
                desc: '',
                isVideo: true,
                videoUrl: item.url
            })) : []);
        }).fail(function() {
            // 都失败
            renderResourceList([]);
            alert('加载资源列表失败');
        });
    });
}

/**
 * 渲染资源列表
 * @param {Array} resources 资源列表
 */
function renderResourceList(resources) {
    if (resources.length > 0) {
        $('#empty-state').hide();
        $('#knowledge-table-container').show();
        
        let html = '';
        resources.forEach((item) => {
            // 资源类型文本
            let typeText = '';
            switch (item.type) {
                case 'text': typeText = '文本文件'; break;
                case 'pdf': typeText = 'PDF文件'; break;
                case 'docx': typeText = 'Word文件'; break;
                case 'video': typeText = '视频文件'; break;
                default: typeText = '未知类型';
            }

            // 操作按钮
            let actionBtns = '';
            if (item.isVideo) {
                // 视频操作：观看、下载、删除
                actionBtns = `
                    <button class="action-btn watch-btn" onclick="watchVideo('${encodeURIComponent(item.name)}')">
                        <i class="fa fa-play" aria-hidden="true"></i> 观看
                    </button>
                    <button class="action-btn download-btn" onclick="downloadVideo('${encodeURIComponent(item.name)}')">
                        <i class="fa fa-download" aria-hidden="true"></i> 下载
                    </button>
                    <button class="action-btn delete-btn" onclick="deleteVideo('${encodeURIComponent(item.name)}')">
                        <i class="fa fa-trash" aria-hidden="true"></i> 删除
                    </button>
                `;
            } else {
                // 文档操作：下载、删除
                actionBtns = `
                    <button class="action-btn download-btn" onclick="downloadDocument('${encodeURIComponent(item.name)}')">
                        <i class="fa fa-download" aria-hidden="true"></i> 下载
                    </button>
                    <button class="action-btn delete-btn" onclick="deleteDocument('${encodeURIComponent(item.name)}')">
                        <i class="fa fa-trash" aria-hidden="true"></i> 删除
                    </button>
                `;
            }

            html += `
            <tr>
                <td>${item.id}</td>
                <td>${item.name}</td>
                <td>${typeText}</td>
                <td>${item.desc || '-'}</td>
                <td>${actionBtns}</td>
            </tr>
            `;
        });
        $('#knowledge-list').html(html);
    } else {
        $('#knowledge-table-container').hide();
        $('#empty-state').show();
    }
}

/**
 * 上传文档
 * @param {String} desc 资源说明
 * @param {String} fileType 文件类型（txt/pdf/docx）
 * @param {File} file 文件对象
 */
function uploadDocument(desc, fileType, file) {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('name', desc);
    formData.append('type', fileType);

    $.ajax({
        url: '/api/knowledge/upload/file',
        type: 'POST',
        data: formData,
        contentType: false,
        processData: false,
        success: function(data) {
            if (data.success) {
                alert(`文档 "${file.name}" 上传成功！`);
                resetUploadForm();
                loadAllResources();
            } else {
                alert('上传失败: ' + (data.message || '未知错误'));
            }
        },
        error: function(xhr) {
            try {
                const errorData = JSON.parse(xhr.responseText);
                alert('上传失败: ' + errorData.message);
            } catch (e) {
                alert('上传失败，请重试');
            }
        }
    });
}

/**
 * 上传视频
 * @param {String} desc 资源说明
 * @param {File} file 文件对象
 */
function uploadVideo(desc, file) {
    const formData = new FormData();
    formData.append('video', file);
    formData.append('desc', desc);

    $.ajax({
        url: '/api/knowledge/upload/video',
        type: 'POST',
        data: formData,
        contentType: false,
        processData: false,
        success: function(data) {
            if (data.success) {
                alert(`视频 "${data.video_name}" 上传成功！`);
                resetUploadForm();
                loadAllResources();
            } else {
                alert('上传失败: ' + (data.message || '未知错误'));
            }
        },
        error: function(xhr) {
            try {
                const errorData = JSON.parse(xhr.responseText);
                alert('上传失败: ' + errorData.message);
            } catch (e) {
                alert('上传失败，请重试');
            }
        }
    });
}

/**
 * 观看视频
 * @param {String} videoName 视频文件名（已编码）
 */
function watchVideo(videoName) {
    const decodedName = decodeURIComponent(videoName);
    const videoUrl = `/api/knowledge/video/${encodeURIComponent(decodedName)}`;
    
    // 设置视频源并显示弹窗
    const videoPlayer = $('#video-player')[0];
    videoPlayer.src = videoUrl;
    $('#video-modal').show();
    
    // 预加载视频
    videoPlayer.load();
}

/**
 * 下载文档
 * @param {String} fileName 文档名（已编码）
 */
function downloadDocument(fileName) {
    const decodedName = decodeURIComponent(fileName);
    const downloadUrl = `/api/knowledge/download/${encodeURIComponent(decodedName)}`;
    
    // 创建临时a标签下载，确保文件名正确
    const a = document.createElement('a');
    a.href = downloadUrl;
    a.download = decodedName; // 保留原文件名+后缀
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}

/**
 * 下载视频
 * @param {String} videoName 视频名（已编码）
 */
function downloadVideo(videoName) {
    const decodedName = decodeURIComponent(videoName);
    const downloadUrl = `/api/knowledge/video/${encodeURIComponent(decodedName)}`;
    
    // 创建临时a标签下载，确保文件名正确
    const a = document.createElement('a');
    a.href = downloadUrl;
    a.download = decodedName; // 保留原视频名+后缀
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}

/**
 * 删除文档
 * @param {String} fileName 文档名（已编码）
 */
function deleteDocument(fileName) {
    const decodedName = decodeURIComponent(fileName);
    if (confirm(`确定要删除文档 "${decodedName}" 吗？删除后无法恢复！`)) {
        $.ajax({
            url: `/api/knowledge/delete/${encodeURIComponent(decodedName)}`,
            type: 'DELETE',
            success: function(data) {
                if (data.success) {
                    alert('删除成功');
                    loadAllResources();
                } else {
                    alert('删除失败: ' + (data.message || '未知错误'));
                }
            },
            error: function() {
                alert('删除失败，请重试');
            }
        });
    }
}

/**
 * 删除视频
 * @param {String} videoName 视频名（已编码）
 */
function deleteVideo(videoName) {
    const decodedName = decodeURIComponent(videoName);
    if (confirm(`确定要删除视频 "${decodedName}" 吗？删除后无法恢复！`)) {
        $.ajax({
            url: `/api/knowledge/video/delete/${encodeURIComponent(decodedName)}`,
            type: 'DELETE',
            success: function(data) {
                if (data.success) {
                    alert('删除成功');
                    loadAllResources();
                } else {
                    alert('删除失败: ' + (data.message || '未知错误'));
                }
            },
            error: function() {
                alert('删除失败，请重试');
            }
        });
    }
}

/**
 * 重置上传表单
 */
function resetUploadForm() {
    $('#file-upload').val('');
    $('#resource-name').val('');
    $('#resource-type').val('document');
}