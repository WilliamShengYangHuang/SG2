import os
import sys
import copy
import time
import math
import json
import glob
import shutil
import zipfile
import subprocess

# ==========================================
# 1. 環境準備
# ==========================================
print("⏳ 正在檢查環境...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _base_path(*parts):
    return os.path.join(BASE_DIR, *parts)


def install_package(package):
    os.system(f"pip install {package}")

try:
    import gradio
except ImportError:
    print("正在安裝 gradio...")
    install_package("gradio")

try:
    import imageio
except ImportError:
    print("正在安裝 imageio...")
    install_package("imageio[ffmpeg]")

try:
    import lpips
except ImportError:
    print("正在安裝 lpips...")
    install_package("lpips")

try:
    import matplotlib
except ImportError:
    print("正在安裝 matplotlib...")
    install_package("matplotlib")

# 下載 StyleGAN3
if not os.path.exists(_base_path("stylegan3")):
    print("⏳ 正在下載 StyleGAN3 原始碼...")
    os.system(f"git clone https://github.com/NVlabs/stylegan3 \"{_base_path('stylegan3')}\"")

if "stylegan3" not in sys.path:
    sys.path.append(_base_path("stylegan3"))

# ==========================================
# 2. 自動修補 (免編譯 CUDA 外掛，改用 PyTorch 原生實作)
# ==========================================
def patch_file(path, target, replacement):
    full_path = _base_path("stylegan3", path)
    if os.path.exists(full_path):
        with open(full_path, 'r') as f:
            content = f.read()
        if target in content:
            content = content.replace(target, replacement)
            with open(full_path, 'w') as f:
                f.write(content)

patch_file('torch_utils/ops/bias_act.py', "impl = 'cuda'", "impl = 'ref'")
patch_file('torch_utils/ops/bias_act.py', "impl='cuda'", "impl='ref'")
patch_file('torch_utils/ops/upfirdn2d.py', "impl = 'cuda'", "impl = 'ref'")
patch_file('torch_utils/ops/upfirdn2d.py', "impl='cuda'", "impl='ref'")
# 針對函式預設參數的補丁 (部分版本使用不同的寫法)
patch_file(
    'torch_utils/ops/bias_act.py',
    "impl = 'cuda' if x.device.type == 'cuda' else 'ref'",
    "impl = 'ref'"
)
patch_file(
    'torch_utils/ops/upfirdn2d.py',
    "impl = 'cuda' if x.device.type == 'cuda' else 'ref'",
    "impl = 'ref'"
)

# ==========================================
# 3. 匯入模組
# ==========================================
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import PIL.Image
import gradio as gr
import dnnlib
import legacy
import imageio
import lpips
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# 4. 載入模型 (全域變數化)
# ==========================================
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f"✅ 硬體加速: {device}")

# 全域變數
G = None  # 生成器
percept_loss = None  # Loss

# 預設模型 (教堂)
DEFAULT_MODEL = 'https://nvlabs-fi-cdn.nvidia.com/stylegan2/networks/stylegan2-church-config-f.pkl'

def load_model(url_or_path):
    global G, percept_loss
    print(f"⏳ 正在載入模型: {url_or_path} ...")
    try:
        if os.path.exists(url_or_path):
            with open(url_or_path, "rb") as f:
                G = legacy.load_network_pkl(f)['G_ema'].to(device)
        else:
            with dnnlib.util.open_url(url_or_path) as f:
                G = legacy.load_network_pkl(f)['G_ema'].to(device)

        if percept_loss is None:
            percept_loss = lpips.LPIPS(net='vgg').to(device)

        return f"✅ 成功載入模型！解析度: {G.img_resolution}x{G.img_resolution}"
    except Exception as e:
        return f"❌ 載入失敗: {str(e)}"

def load_local_file(file_obj):
    if file_obj is None:
        return "❌ 錯誤：未選擇任何文件。"
    file_path = file_obj.name if hasattr(file_obj, 'name') else file_obj
    return load_model(file_path)

# 初始載入
try:
    print(load_model(DEFAULT_MODEL))
except Exception as e:
    print(f"❌ 初始模型載入失敗: {e}")

# 全域變數 - 應用邏輯
global_latents = {
    "latent_a": None, "img_a": None,
    "latent_b": None, "img_b": None,
    "space_type": "W+"
}

# 全域變數 - 訓練狀態追蹤
current_training_process = None
current_run_dir = None
current_training_log_handle = None


def _validate_model_loaded():
    if G is None:
        return False, "❌ 尚未載入模型，請先到「模型設定」載入模型。"
    return True, ""


def _ease_ratio(t, curve="linear"):
    t = float(max(0.0, min(1.0, t)))
    if curve == "ease-in":
        return t * t
    if curve == "ease-out":
        return 1.0 - (1.0 - t) * (1.0 - t)
    if curve == "ease-in-out":
        return 0.5 - 0.5 * math.cos(math.pi * t)
    if curve == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    return t


def _mix_schedule(index, total_frames, curve="linear", loop_mode="one-way"):
    if total_frames <= 1:
        return 0.0
    base = index / float(total_frames - 1)
    if loop_mode == "ping-pong":
        # 0->1 then 1->0 over one cycle
        base = 2.0 * base if base <= 0.5 else 2.0 * (1.0 - base)
    return _ease_ratio(base, curve)


def _generate_from_mixed_latent(mix, use_upscale, use_custom_latents, seed_a=0, seed_b=0, truncation=0.7):
    img_tensor = None
    if use_custom_latents:
        if global_latents["latent_a"] is None:
            return None
        lat1 = global_latents["latent_a"]
        lat2 = global_latents["latent_b"] if global_latents["latent_b"] is not None else lat1
        st = global_latents["space_type"]

        if st == "Z":
            z_mixed = slerp(mix, lat1, lat2)
            w_mixed = G.mapping(z_mixed, None)
            img_tensor = G.synthesis(w_mixed, noise_mode='const')
        elif st == "W":
            w_mixed = torch.lerp(lat1, lat2, float(mix))
            w_plus = w_mixed.unsqueeze(1).repeat(1, G.num_ws, 1)
            img_tensor = G.synthesis(w_plus, noise_mode='const')
        else:  # W+
            w_mixed = torch.lerp(lat1, lat2, float(mix))
            img_tensor = G.synthesis(w_mixed, noise_mode='const')
    else:
        z1 = torch.from_numpy(np.random.RandomState(int(seed_a)).randn(1, G.z_dim)).to(device)
        z2 = torch.from_numpy(np.random.RandomState(int(seed_b)).randn(1, G.z_dim)).to(device)
        w1 = G.mapping(z1, None, truncation_psi=float(truncation))
        w2 = G.mapping(z2, None, truncation_psi=float(truncation))
        w_mixed = torch.lerp(w1, w2, float(mix))
        img_tensor = G.synthesis(w_mixed, noise_mode='const')

    if use_upscale:
        img_tensor = upscale_image(img_tensor, scale=4)
    return tensor_to_pil(img_tensor)


def generate_seed_explorer(seed_base, seed_stride, sample_count, truncation, use_upscale, progress=gr.Progress()):
    ok, msg = _validate_model_loaded()
    if not ok:
        return [], msg

    seed_base = int(seed_base)
    seed_stride = max(1, int(seed_stride))
    sample_count = max(1, int(sample_count))
    gallery_items = []

    with torch.no_grad():
        for i in range(sample_count):
            progress(i / sample_count, desc=f"探索 latent seed {i + 1}/{sample_count}")
            seed_val = seed_base + i * seed_stride
            z = torch.from_numpy(np.random.RandomState(seed_val).randn(1, G.z_dim)).to(device)
            w = G.mapping(z, None, truncation_psi=float(truncation))
            img_tensor = G.synthesis(w, noise_mode='const')
            if use_upscale:
                img_tensor = upscale_image(img_tensor, scale=4)
            gallery_items.append((tensor_to_pil(img_tensor), f"seed={seed_val}"))

    return gallery_items, f"✅ 已產生 {len(gallery_items)} 張 latent 探索圖。"


def randomize_seed_pair():
    a = int(np.random.randint(0, 10001))
    b = int(np.random.randint(0, 10001))
    return a, b

# ==========================================
# 5. 訓練與數據集處理模組 (拖拽 / 上傳 ZIP / 本地路徑 + 裁切)
# ==========================================

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def _pack_image_paths_to_dataset(image_paths, resolution, output_zip="custom_dataset.zip"):
    """
    共用的打包邏輯：把一批圖片路徑做「置中裁切 + resize」後打包成 StyleGAN 用的 dataset zip。
    """
    count = 0
    output_zip = output_zip if os.path.isabs(output_zip) else _base_path(output_zip)
    with zipfile.ZipFile(output_zip, 'w') as zf:
        for file_path in image_paths:
            try:
                img = PIL.Image.open(file_path).convert('RGB')

                w, h = img.size
                short_edge = min(w, h)
                left = (w - short_edge) // 2
                top = (h - short_edge) // 2
                right = left + short_edge
                bottom = top + short_edge
                img = img.crop((left, top, right, bottom))

                img = img.resize((resolution, resolution), PIL.Image.LANCZOS)

                img_name = f"{count:05d}.png"
                import io
                img_byte_arr = io.BytesIO()
                img.save(img_byte_arr, format='PNG')
                zf.writestr(img_name, img_byte_arr.getvalue())

                count += 1
            except Exception as e:
                print(f"跳過錯誤圖片 ({file_path}): {e}")
    return count


def process_uploaded_files(files, resolution=256):
    """
    處理使用者「拖拽多張圖片」上傳的一批圖片。
    ⚠️ 注意：Gradio 的多檔拖曳是一張一張經瀏覽器上傳的，數量一多（幾百張以上）
    很容易卡住甚至逾時，尤其是透過 share=True 的公開連結。
    幾百張以上的資料集建議改用「上傳單一 ZIP 檔」或「Colab 本地資料夾路徑」。
    """
    if not files:
        return "❌ 錯誤：未上傳任何圖片！"

    resolution = int(resolution)
    print(f"📂 正在處理 {len(files)} 張圖片，目標解析度: {resolution}x{resolution} (含中心裁切)...")

    image_paths = [f.name if hasattr(f, 'name') else f for f in files]
    try:
        count = _pack_image_paths_to_dataset(image_paths, resolution)
        return f"✅ 預處理完成！成功打包 {count} 張圖片 (已自動裁切並縮放)。"
    except Exception as e:
        return f"❌ 處理失敗: {str(e)}"


def process_zip_upload(zip_file, resolution=256):
    """
    處理使用者上傳的「單一 ZIP 檔」（裡面包含很多圖片，可以有子資料夾）。
    只需要一次上傳、一個檔案，遠比拖曳上千張圖片快很多、也不容易卡住。
    """
    if zip_file is None:
        return "❌ 錯誤：尚未上傳 ZIP 檔。"

    resolution = int(resolution)
    zip_path = zip_file.name if hasattr(zip_file, 'name') else zip_file
    extract_dir = _base_path("uploaded_dataset_extracted")

    try:
        if os.path.exists(extract_dir):
            shutil.rmtree(extract_dir)
        os.makedirs(extract_dir, exist_ok=True)

        print(f"📦 正在解壓縮 {zip_path} ...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_dir)

        image_paths = []
        for root, _, filenames in os.walk(extract_dir):
            for fn in filenames:
                if fn.lower().endswith(IMAGE_EXTS):
                    image_paths.append(os.path.join(root, fn))

        if not image_paths:
            return f"❌ 在 ZIP 檔中找不到任何圖片 (支援 {', '.join(IMAGE_EXTS)})。"

        print(f"📂 在 ZIP 中找到 {len(image_paths)} 張圖片，目標解析度: {resolution}x{resolution} ...")
        count = _pack_image_paths_to_dataset(image_paths, resolution)
        return f"✅ 預處理完成！成功打包 {count} / {len(image_paths)} 張圖片 (已自動裁切並縮放)。"
    except Exception as e:
        return f"❌ 處理失敗: {str(e)}"


def process_local_folder(folder_path, resolution=256):
    """
    直接處理 Colab 檔案系統上已經存在的資料夾（例如你自己 !unzip 解壓過、
    或用 Google Drive 掛載進來的圖片資料夾）。完全不經過瀏覽器上傳，速度最快、最不容易卡住，
    是圖片數量很多（幾千張以上）時最推薦的作法。
    """
    if not folder_path or not os.path.exists(folder_path):
        return f"❌ 錯誤：找不到路徑 '{folder_path}'，請確認 Colab 上此資料夾確實存在。"

    resolution = int(resolution)
    image_paths = []
    for root, _, filenames in os.walk(folder_path):
        for fn in filenames:
            if fn.lower().endswith(IMAGE_EXTS):
                image_paths.append(os.path.join(root, fn))

    if not image_paths:
        return f"❌ 在 '{folder_path}' 中找不到任何圖片 (支援 {', '.join(IMAGE_EXTS)})。"

    print(f"📂 在 '{folder_path}' 中找到 {len(image_paths)} 張圖片，目標解析度: {resolution}x{resolution} ...")
    try:
        count = _pack_image_paths_to_dataset(image_paths, resolution)
        return f"✅ 預處理完成！成功打包 {count} / {len(image_paths)} 張圖片 (已自動裁切並縮放)。"
    except Exception as e:
        return f"❌ 處理失敗: {str(e)}"




def start_training(dataset_zip, resume_pkl, kimg, batch_size):
    """
    啟動背景訓練程序 (非阻塞)。
    不再用 readline() 卡住 Gradio 的請求執行緒；
    改成偵測新建立的 run 資料夾，並把路徑記錄下來供「訓練監控」分頁讀取 stats.jsonl。
    """
    global current_training_process, current_run_dir, current_training_log_handle

    dataset_zip = dataset_zip if os.path.isabs(dataset_zip) else _base_path(dataset_zip)
    if not os.path.exists(dataset_zip):
        return "❌ 錯誤：找不到數據集 zip 檔，請先執行「處理數據集」。"

    if current_training_process is not None and current_training_process.poll() is None:
        return "⚠️ 已經有一個訓練程序在執行中，請先「停止訓練」再重新啟動。"

    outdir = _base_path("training_runs")
    os.makedirs(outdir, exist_ok=True)

    existing_runs = set(glob.glob(os.path.join(outdir, "0*")))

    cmd = [
        sys.executable, _base_path("stylegan3", "train.py"),
        "--outdir", outdir,
        "--cfg", "stylegan2",
        "--data", dataset_zip,
        "--gpus", "1",
        "--batch", str(int(batch_size)),
        "--gamma", "10",
        "--kimg", str(int(kimg)),
        "--snap", "5",
        "--aug", "ada"  # 開啟 ADA 數據增強
    ]

    if resume_pkl and resume_pkl != "None":
        cmd.extend(["--resume", resume_pkl])

    print(f"🚀 執行命令: {' '.join(cmd)}")

    log_path = os.path.join(outdir, "train_launch.log")
    if current_training_log_handle is not None and not current_training_log_handle.closed:
        current_training_log_handle.close()
    current_training_log_handle = open(log_path, "w")
    current_training_process = subprocess.Popen(cmd, stdout=current_training_log_handle, stderr=subprocess.STDOUT, text=True)

    # 等待新的 run 資料夾出現 (最多等 60 秒，StyleGAN 初始化可能較久)
    run_dir = None
    for _ in range(60):
        time.sleep(1)
        new_runs = set(glob.glob(os.path.join(outdir, "0*"))) - existing_runs
        if new_runs:
            run_dir = sorted(new_runs)[-1]
            break
        if current_training_process.poll() is not None:
            # 程序已經結束（通常代表啟動失敗）
            break

    current_run_dir = run_dir

    msg = "🚀 訓練已在後台啟動！\n包含功能：\n1. 自動數據增強 (ADA)\n2. 遷移學習\n\n"
    if run_dir:
        msg += f"✅ 偵測到訓練資料夾: {run_dir}\n請切換到「📊 訓練監控」分頁查看即時損失曲線。"
    elif current_training_process.poll() is not None:
        msg += "❌ 訓練程序似乎已提前結束，請查看 training_runs/train_launch.log 排查錯誤。"
    else:
        msg += "⚠️ 尚未偵測到訓練資料夾，請稍後到「📊 訓練監控」分頁點擊「刷新」。"
    return msg


def stop_training():
    global current_training_process, current_training_log_handle
    if current_training_process is not None and current_training_process.poll() is None:
        current_training_process.terminate()
        if current_training_log_handle is not None and not current_training_log_handle.closed:
            current_training_log_handle.close()
        current_training_process = None
        return "⏹️ 已送出停止訓練信號 (程序可能需要幾秒鐘才會完全結束)。"
    return "⚠️ 目前沒有正在執行的訓練程序。"


# ==========================================
# 5b. 訓練監控：讀取 stylegan3 寫出的 stats.jsonl 並畫出損失曲線
# ==========================================

def _resolve_run_dir():
    global current_run_dir
    if current_run_dir is None or not os.path.exists(current_run_dir):
        runs = sorted(glob.glob(os.path.join(_base_path("training_runs"), "0*")))
        if runs:
            current_run_dir = runs[-1]
    return current_run_dir


def read_training_stats(run_dir):
    """解析 stylegan3/stylegan2-ada 訓練時寫出的 stats.jsonl。
    每一行格式大致為: {"Loss/G/loss": {"mean": ...}, "Loss/D/loss": {"mean": ...}, "Progress/kimg": {"mean": ...}, ...}
    """
    stats_path = os.path.join(run_dir, "stats.jsonl")
    kimg_list, g_loss_list, d_loss_list = [], [], []
    if not os.path.exists(stats_path):
        return kimg_list, g_loss_list, d_loss_list

    with open(stats_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            kimg_entry = data.get("Progress/kimg")
            g_entry = data.get("Loss/G/loss")
            d_entry = data.get("Loss/D/loss")
            if kimg_entry is None or g_entry is None or d_entry is None:
                continue

            kimg_list.append(kimg_entry.get("mean"))
            g_loss_list.append(g_entry.get("mean"))
            d_loss_list.append(d_entry.get("mean"))

    return kimg_list, g_loss_list, d_loss_list


def plot_training_curves():
    run_dir = _resolve_run_dir()
    fig, ax = plt.subplots(figsize=(7, 4))

    if run_dir is None:
        ax.set_title("尚未偵測到任何訓練紀錄\n（請先啟動訓練）")
        ax.axis("off")
        return fig

    kimg, g_loss, d_loss = read_training_stats(run_dir)
    if not kimg:
        ax.set_title(f"等待訓練資料寫入中...\n({os.path.basename(run_dir)})")
        ax.axis("off")
        return fig

    ax.plot(kimg, g_loss, label="G Loss", color="#4682B4")
    ax.plot(kimg, d_loss, label="D Loss", color="#DC143C")
    ax.set_xlabel("kimg (已訓練的千張圖片數)")
    ax.set_ylabel("Loss")
    ax.set_title(f"訓練損失曲線 - {os.path.basename(run_dir)}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def load_latest_snapshot():
    run_dir = _resolve_run_dir()
    if run_dir is None:
        return "❌ 找不到訓練資料夾，請先啟動一次訓練。"

    snapshots = sorted(glob.glob(os.path.join(run_dir, "network-snapshot-*.pkl")))
    if not snapshots:
        return "❌ 尚未產生任何 snapshot (通常每個 --snap 週期才會存一次)，請稍候再試。"

    latest = snapshots[-1]
    return f"📥 找到最新 snapshot: {os.path.basename(latest)}\n" + load_model(latest)


# ==========================================
# 6. 核心邏輯 (含 Perfect Loop & Noise Reset)
# ==========================================

def tensor_to_pil(img_tensor):
    img = (img_tensor.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    return PIL.Image.fromarray(img[0].cpu().numpy(), 'RGB')

def upscale_image(img_tensor, scale=4):
    return F.interpolate(img_tensor, scale_factor=scale, mode='bicubic', align_corners=False)

def slerp(val, low, high):
    if not torch.is_tensor(val):
        val = torch.tensor(float(val), device=low.device, dtype=low.dtype)
    val = val.to(device=low.device, dtype=low.dtype)
    low_norm = low / torch.norm(low, dim=1, keepdim=True)
    high_norm = high / torch.norm(high, dim=1, keepdim=True)
    dot = (low_norm * high_norm).sum(1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    so = torch.where(so.abs() < 1e-7, torch.ones_like(so), so)
    res = (torch.sin((1.0 - val) * omega) / so).unsqueeze(1) * low + (torch.sin(val * omega) / so).unsqueeze(1) * high
    return res

def project_image(target_pil, space_type="W+", steps=600, progress=gr.Progress()):
    if target_pil is None: return None, None
    if G is None: return None, None

    target_pil = target_pil.resize((G.img_resolution, G.img_resolution), PIL.Image.LANCZOS)
    target_tensor = torch.from_numpy(np.array(target_pil)).float().to(device)
    target_tensor = target_tensor.permute(2, 0, 1).unsqueeze(0)
    target_tensor = (target_tensor / 127.5) - 1.0

    latent_opt = None
    if space_type == "Z":
        z_init = torch.randn(1, G.z_dim, device=device)
        latent_opt = z_init.clone().detach().requires_grad_(True)
        lr = 0.05
    elif space_type == "W":
        w_avg = G.mapping.w_avg.unsqueeze(0)
        latent_opt = w_avg.clone().detach().requires_grad_(True)
        lr = 0.05
    else:  # W+
        w_avg = G.mapping.w_avg.unsqueeze(0).unsqueeze(0).repeat(1, G.num_ws, 1)
        latent_opt = w_avg.clone().detach().requires_grad_(True)
        lr = 0.1

    # 備份原始 Noise Buffers (完美接續的核心)
    noise_bufs = {name: buf for (name, buf) in G.synthesis.named_buffers() if 'noise_const' in name}
    original_noise_values = {name: buf.clone() for name, buf in noise_bufs.items()}

    optimizer = optim.Adam([
        {'params': [latent_opt], 'lr': lr},
        {'params': noise_bufs.values(), 'lr': 0.15}
    ], betas=(0.9, 0.999), eps=1e-8)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=0.01)

    for i in range(steps):
        optimizer.zero_grad()
        if space_type == "Z":
            w = G.mapping(latent_opt, None)
            synth_img = G.synthesis(w, force_fp32=True)
        elif space_type == "W":
            w_plus = latent_opt.unsqueeze(1).repeat(1, G.num_ws, 1)
            synth_img = G.synthesis(w_plus, force_fp32=True)
        else:  # W+
            synth_img = G.synthesis(latent_opt, force_fp32=True)

        mse_loss = F.mse_loss(synth_img, target_tensor)
        p_loss = percept_loss(synth_img, target_tensor).sum()
        noise_reg_loss = 0.0
        for noise in noise_bufs.values(): noise_reg_loss += noise.mean() ** 2
        loss = mse_loss + 2.0 * p_loss + 1e-4 * noise_reg_loss

        loss.backward()
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            for buf in noise_bufs.values(): buf.clamp_(-2, 2)

        if i % 100 == 0:
            progress(i / steps, desc=f"優化中... Loss: {loss.item():.4f}")

    with torch.no_grad():
        if space_type == "Z":
            final_img_tensor = G.synthesis(G.mapping(latent_opt, None), force_fp32=True)
        elif space_type == "W":
            final_img_tensor = G.synthesis(latent_opt.unsqueeze(1).repeat(1, G.num_ws, 1), force_fp32=True)
        else:
            final_img_tensor = G.synthesis(latent_opt, force_fp32=True)

    final_pil = tensor_to_pil(final_img_tensor)

    with torch.no_grad():
        for name, buf in noise_bufs.items():
            buf.copy_(original_noise_values[name])

    return latent_opt.detach(), final_pil

def run_projection(img_a, img_b, space_choice, lock_a, steps=300, progress=gr.Progress()):
    global global_latents
    global_latents["space_type"] = space_choice
    steps = int(steps)
    res_img_a, res_img_b = None, None

    if lock_a and global_latents["latent_a"] is not None:
        print("🔒 Image A 已鎖定，使用現有 Latent。")
        res_img_a = global_latents["img_a"]
    elif img_a is not None:
        progress(0.1, desc=f"分析 A...")
        lat_a, res_img_a = project_image(img_a, space_choice, steps=steps, progress=progress)
        global_latents["latent_a"] = lat_a
        global_latents["img_a"] = res_img_a
    elif global_latents["img_a"] is not None:
        res_img_a = global_latents["img_a"]

    if img_b is not None:
        progress(0.6, desc=f"分析 B...")
        lat_b, res_img_b = project_image(img_b, space_choice, steps=steps, progress=progress)
        global_latents["latent_b"] = lat_b
        global_latents["img_b"] = res_img_b
    elif global_latents["img_b"] is not None:
        res_img_b = global_latents["img_b"]

    return res_img_a, res_img_b, f"✅ 分析完成！", True

def swap_b_to_a(current_img_b_in_ui):
    global global_latents
    if global_latents["latent_b"] is None:
        return [gr.update() for _ in range(7)]

    global_latents["latent_a"] = global_latents["latent_b"].clone()
    global_latents["img_a"] = global_latents["img_b"].copy()
    global_latents["latent_b"] = None
    global_latents["img_b"] = None

    new_recon_a = global_latents["img_a"]
    new_upload_a = current_img_b_in_ui

    return (
        new_recon_a,
        gr.update(value=None),
        "✅ B 已移至 A！",
        gr.update(value=new_upload_a),
        gr.update(value=None),
        True,
        new_recon_a
    )

def enable_custom(): return True
def disable_custom(): return False
def download_recon_a():
    if global_latents["img_a"] is None: return None
    output_path = _base_path("reconstruction_a.png")
    global_latents["img_a"].save(output_path)
    return output_path
def download_recon_b():
    if global_latents["img_b"] is None: return None
    output_path = _base_path("reconstruction_b.png")
    global_latents["img_b"].save(output_path)
    return output_path

def generate_image_wrapper(mix, use_upscale, use_custom_latents, seed_a=0, seed_b=0, truncation=0.7):
    try:
        ok, _ = _validate_model_loaded()
        if not ok:
            return None
        with torch.no_grad():
            return _generate_from_mixed_latent(mix, use_upscale, use_custom_latents, seed_a, seed_b, truncation)
    except Exception as e:
        print(e)
        return None

def generate_latent_walk_frames(num_frames, use_upscale, use_custom_latents, curve, loop_mode, seed_a=0, seed_b=0, truncation=0.7,
                                 progress=gr.Progress()):
    """
    產生一系列 Image A -> Image B 的插值靜態圖 (latent walk)，回傳給 Gallery 顯示。
    使用者可以直接下載其中任何一張，或用來拼接動畫。
    """
    ok, msg = _validate_model_loaded()
    if not ok:
        return []
    num_frames = max(2, int(num_frames))
    frames = []
    for i in range(num_frames):
        progress(i / num_frames, desc=f"產生第 {i + 1}/{num_frames} 張插值圖片...")
        t = _mix_schedule(i, num_frames, curve=curve, loop_mode=loop_mode)
        img = generate_image_wrapper(t, use_upscale, use_custom_latents, seed_a, seed_b, truncation)
        if img is not None:
            frames.append(img)
    return frames

def generate_video_wrapper(duration, fps, use_upscale, use_custom_latents, curve, loop_mode, seed_a=0, seed_b=0, truncation=0.7, progress=gr.Progress()):
    output_path = _base_path("morph_auto.mp4")
    total_frames = max(2, int(float(duration) * float(fps)))
    batch_size = 4

    try:
        ok, _ = _validate_model_loaded()
        if not ok:
            return None
        with torch.no_grad():
            lat1, lat2 = None, None
            st = "W+"
            if use_custom_latents:
                if global_latents["latent_a"] is None: return None
                lat1 = global_latents["latent_a"]
                lat2 = global_latents["latent_b"] if global_latents["latent_b"] is not None else lat1
                st = global_latents["space_type"]
            else:
                lat1 = torch.from_numpy(np.random.RandomState(int(seed_a)).randn(1, G.z_dim)).to(device)
                lat2 = torch.from_numpy(np.random.RandomState(int(seed_b)).randn(1, G.z_dim)).to(device)
                st = "Z_seed"

            writer = imageio.get_writer(output_path, fps=fps, codec='libx264', quality=9, pixelformat='yuv420p')

            for i in range(0, total_frames, batch_size):
                progress(i / total_frames, desc=f"渲染中 {i}/{total_frames}")
                current_batch_size = min(batch_size, total_frames - i)
                t_values = [_mix_schedule(i + j, total_frames, curve=curve, loop_mode=loop_mode) for j in range(current_batch_size)]
                t_ratio = torch.tensor(t_values, device=device, dtype=torch.float32)

                img_batch = None
                if st == "Z":
                    z_interp_list = []
                    for t in t_ratio:
                        z_interp_list.append(slerp(t, lat1, lat2))
                    z_batch = torch.cat(z_interp_list, dim=0)
                    w_batch = G.mapping(z_batch, None)
                    img_batch = G.synthesis(w_batch, noise_mode='const')
                elif st == "Z_seed":
                    w1 = G.mapping(lat1, None, truncation_psi=truncation)
                    w2 = G.mapping(lat2, None, truncation_psi=truncation)
                    w1_b = w1.repeat(current_batch_size, 1, 1)
                    w2_b = w2.repeat(current_batch_size, 1, 1)
                    t_b = t_ratio.view(-1, 1, 1)
                    w_mix = w1_b + (w2_b - w1_b) * t_b
                    img_batch = G.synthesis(w_mix, noise_mode='const')
                elif st == "W":
                    lat1_b = lat1.repeat(current_batch_size, 1)
                    lat2_b = lat2.repeat(current_batch_size, 1)
                    t_b = t_ratio.view(-1, 1)
                    w_mix = lat1_b + (lat2_b - lat1_b) * t_b
                    w_plus = w_mix.unsqueeze(1).repeat(1, G.num_ws, 1)
                    img_batch = G.synthesis(w_plus, noise_mode='const')
                else:
                    lat1_b = lat1.repeat(current_batch_size, 1, 1)
                    lat2_b = lat2.repeat(current_batch_size, 1, 1)
                    t_b = t_ratio.view(-1, 1, 1)
                    w_mix = lat1_b + (lat2_b - lat1_b) * t_b
                    img_batch = G.synthesis(w_mix, noise_mode='const')

                if use_upscale: img_batch = upscale_image(img_batch, scale=4)

                img_batch = (img_batch.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()
                for frame in img_batch: writer.append_data(frame)

            writer.close()
            return output_path

    except Exception as e:
        import traceback
        traceback.print_exc()
        return None

# ==========================================
# 7. 介面設定
# ==========================================
custom_css = """
:root {
    --bg1: #f7f2ea;
    --bg2: #efe5d8;
    --ink: #1f2933;
    --muted: #52606d;
    --line: #d9cbb8;
    --card: rgba(255, 255, 255, 0.72);
    --shadow: 0 12px 24px rgba(96, 78, 52, 0.12);
}

.gradio-container {
    background: radial-gradient(circle at 10% 0%, var(--bg2), var(--bg1) 42%, #fbf8f3 100%);
    color: var(--ink);
    font-family: "Poppins", "Noto Sans TC", "Segoe UI", sans-serif;
}

.gr-block, .gr-panel {
    border: 1px solid var(--line) !important;
    border-radius: 16px !important;
    background: var(--card) !important;
    box-shadow: var(--shadow) !important;
}

.gr-markdown p {
    color: var(--muted);
}

#btn_proj { background: linear-gradient(135deg, #1d718b, #0b4f64) !important; color: white !important; font-weight: 700; height: 54px; }
#btn_vid { background: linear-gradient(135deg, #1b8b60, #0d6b47) !important; color: white !important; margin-top: 10px; font-weight: 700; }
#btn_walk { background: linear-gradient(135deg, #c26415, #8f480f) !important; color: white !important; margin-top: 10px; font-weight: 700; }
#btn_explore { background: linear-gradient(135deg, #b14e2f, #7d3019) !important; color: white !important; margin-top: 10px; font-weight: 700; }
#btn_rand_seed { background-color: #f0c86d !important; color: #3d2a0f !important; font-weight: 700; }
#btn_dl { background-color: #6c757d !important; color: white !important; font-size: 0.9em; margin-top: 5px; }
#btn_swap { background-color: #f08b37 !important; color: white !important; font-weight: 700; margin-top: 5px; border: 2px dashed rgba(255,255,255,0.8); }
#btn_load { background-color: #315d7a !important; color: white !important; font-weight: 700; }
#btn_load_local { background-color: #2c4f66 !important; color: white !important; font-weight: 700; }
#btn_process { background-color: #2f8b8a !important; color: white !important; }
#btn_train { background-color: #a73333 !important; color: white !important; font-weight: 700; }
#btn_stop { background-color: #707070 !important; color: white !important; }
#btn_refresh { background-color: #386bb1 !important; color: white !important; }
#btn_load_snap { background-color: #2f6f36 !important; color: white !important; font-weight: 700; }
"""

with gr.Blocks(css=custom_css, title="StyleGAN2 Flagship Ultimate") as demo:
    gr.Markdown("## ⛪ StyleGAN2 旗艦整合版 (Perfect Loop + Training + Loss 監控 + Latent Walk)")
    gr.Markdown("### 教學與創作模式：先做反推，再做插值探索，再生成影片。內建 queue、背景訓練與 snapshot 快速回載。")

    with gr.Tabs():
        # Tab 1: 生成與編輯
        with gr.TabItem("🎨 生成與編輯 (Inference)"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Tabs() as tabs:
                        with gr.TabItem("🖼️ 圖片反推", id="tab_proj_id") as tab_proj:
                            with gr.Row():
                                upload_a = gr.Image(label="圖片 A", type="pil")
                                upload_b = gr.Image(label="圖片 B", type="pil")

                            space_choice = gr.Radio(["Z", "W", "W+"], value="W+", label="反推空間")
                            proj_steps = gr.Slider(50, 1000, value=300, step=50, label="反推優化步數 (越少越快，但重建品質較低；透過公開分享連結使用時建議 ≤400 以避免請求逾時)")
                            lock_a = gr.Checkbox(label="🔒 鎖定 Image A", value=False)

                            btn_proj = gr.Button("🔮 開始反推分析", elem_id="btn_proj")
                            proj_status = gr.Textbox(label="狀態", value="等待分析...", interactive=False)

                            with gr.Row():
                                with gr.Column():
                                    recon_a = gr.Image(label="重建 A", type="pil", interactive=False)
                                    btn_dl_a = gr.DownloadButton("⬇️ 下載 A", elem_id="btn_dl")
                                with gr.Column():
                                    recon_b = gr.Image(label="重建 B", type="pil", interactive=False)
                                    btn_dl_b = gr.DownloadButton("⬇️ 下載 B", elem_id="btn_dl")

                            btn_swap = gr.Button("🔄 把 B 移到 A (接續生成)", elem_id="btn_swap")

                        with gr.TabItem("🔢 數字種子", id="tab_seed_id") as tab_seed:
                            s_a = gr.Slider(0, 10000, value=100, step=1, label="Seed A")
                            s_b = gr.Slider(0, 10000, value=200, step=1, label="Seed B")
                            truncation = gr.Slider(0.1, 1.0, value=0.7, step=0.05, label="Truncation ψ")
                            btn_rand_seed = gr.Button("🎲 隨機種子組合", elem_id="btn_rand_seed")

                    gr.Markdown("---")
                    use_custom = gr.Checkbox(label="✅ 使用反推結果進行混合", value=True)
                    use_upscale = gr.Checkbox(label="✨ 啟用 4x 超解析度", value=True)

                    mix = gr.Slider(0, 1, 0, label="Mix 進度 (A → B)")
                    interp_curve = gr.Radio(
                        ["linear", "ease-in", "ease-out", "ease-in-out", "smoothstep"],
                        value="smoothstep",
                        label="插值節奏"
                    )
                    loop_mode = gr.Radio(["one-way", "ping-pong"], value="one-way", label="插值路徑")

                    gr.Markdown("### 🧭 Latent Space Explorer (Seed 探索)")
                    with gr.Row():
                        explorer_seed_base = gr.Number(value=100, label="起始 Seed")
                        explorer_seed_stride = gr.Number(value=11, label="Seed 間距")
                        explorer_samples = gr.Slider(4, 24, value=12, step=1, label="探索張數")
                    btn_explore = gr.Button("🔎 生成 Seed 探索圖集", elem_id="btn_explore")
                    explorer_status = gr.Textbox(label="探索狀態", value="等待探索...", interactive=False)
                    out_explorer_gallery = gr.Gallery(label="Latent Explorer", columns=6, height=280)

                    gr.Markdown("### 🎞️ Latent Walk (A → B 插值)")
                    with gr.Row():
                        walk_frames = gr.Slider(2, 60, value=10, step=1, label="插值張數")
                    btn_walk = gr.Button("🖼️ 產生插值圖片序列 (Latent Walk)", elem_id="btn_walk")
                    out_walk_gallery = gr.Gallery(label="插值結果 (A → B)", columns=5, height=300)

                    with gr.Row():
                        duration = gr.Slider(0.5, 30, value=3, step=0.5, label="影片長度 (秒)")
                        fps = gr.Slider(10, 60, value=30, step=1, label="FPS")

                    btn_vid = gr.Button("🎥 生成插值動畫 (mp4)", elem_id="btn_vid")

                with gr.Column(scale=2):
                    with gr.Tabs():
                        with gr.TabItem("🔴 實時混合預覽"):
                            out_mix_preview = gr.Image(label="Mix Result", type="pil", interactive=False)
                        with gr.TabItem("🎬 動畫結果"):
                            out_vid = gr.Video(label="Video Output")

        # Tab 2: 模型設定
        with gr.TabItem("⚙️ 模型設定 (Model)"):
            gr.Markdown("### 🔄 替換生成模型")

            with gr.Group():
                gr.Markdown("### 🌐 選項 A：輸入網址或路徑")
                model_path_input = gr.Textbox(label="模型 URL / Path", value=DEFAULT_MODEL)
                btn_load = gr.Button("📥 載入新模型", elem_id="btn_load")

            with gr.Group():
                gr.Markdown("### 📂 選項 B：上傳本地模型 (.pkl)")
                model_file_input = gr.File(label="拖曳或點擊選擇 .pkl 檔案", file_types=[".pkl"])
                btn_load_local = gr.Button("📥 載入本地文件", elem_id="btn_load_local")

            load_status = gr.Textbox(label="載入狀態", interactive=False)

        # Tab 3: 訓練實驗室
        with gr.TabItem("🏋️‍♀️ 訓練實驗室 (Training)"):
            gr.Markdown("### 📁 第一步：準備數據集")
            gr.Markdown(
                "⚠️ **圖片數量較多時（幾百張以上），請不要用「拖拽多張圖片」**——瀏覽器要一張一張把檔案上傳到 "
                "Colab，數量一多常常會卡在 `Uploading N files...` 動彈不得，尤其是透過 `share=True` 的公開連結。"
                "\n\n以下三種方式擇一使用即可，**目標解析度**設定對三種方式都通用。"
            )

            target_res = gr.Slider(256, 1024, value=256, step=256, label="目標解析度")

            with gr.Tabs():
                with gr.TabItem("🖱️ 拖拽多張圖片 (適合 <100 張)"):
                    dataset_files = gr.File(label="拖拽圖片到此處 (支持多選)", file_count="multiple", file_types=["image"])
                    btn_process = gr.Button("📦 處理並打包數據集", elem_id="btn_process")

                with gr.TabItem("🗜️ 上傳單一 ZIP 檔 (推薦，數百~數千張皆可)"):
                    gr.Markdown("先在本機把所有圖片壓成一個 `.zip`（裡面可以有子資料夾），只需要上傳這一個檔案，"
                                "比一張一張拖曳快非常多、也不容易卡住。")
                    dataset_zip_upload = gr.File(label="上傳圖片 ZIP 檔", file_types=[".zip"])
                    btn_process_zip = gr.Button("📦 解壓縮並打包數據集", elem_id="btn_process")

                with gr.TabItem("📂 Colab 本地資料夾路徑 (最快，免上傳)"):
                    gr.Markdown("如果圖片已經在 Colab 的檔案系統上（例如你自己執行 `!unzip xxx.zip -d /content/my_images`，"
                                "或掛載了 Google Drive），直接填資料夾路徑即可，完全不需要透過瀏覽器上傳，速度最快。")
                    dataset_folder_path = gr.Textbox(label="Colab 本地資料夾路徑", placeholder="/content/my_images")
                    btn_process_folder = gr.Button("📦 處理此資料夾並打包數據集", elem_id="btn_process")

            process_status = gr.Textbox(label="處理狀態")

            gr.Markdown("---")
            gr.Markdown("### 🔥 第二步：開始微調 (Fine-tune)")
            gr.Markdown("基於當前載入的模型進行訓練。⚠️ 注意：訓練耗時，建議開啟 ADA。啟動後訓練會在背景執行，"
                        "請切換到下方「📊 訓練監控」查看即時損失曲線。")


            with gr.Row():
                resume_pkl = gr.Textbox(label="基礎模型 (Resume PKL)", value=DEFAULT_MODEL)
                dataset_zip_path = gr.Textbox(label="數據集 Zip 路徑", value="custom_dataset.zip")

            with gr.Row():
                kimg_input = gr.Number(value=1000, label="訓練長度 (kimg)")
                batch_input = gr.Number(value=4, label="Batch Size")

            with gr.Row():
                btn_train = gr.Button("🚀 啟動訓練", elem_id="btn_train")
                btn_stop = gr.Button("⏹️ 停止訓練", elem_id="btn_stop")
            train_log = gr.Textbox(label="訓練日誌 (Log)", lines=6)

            gr.Markdown("---")
            gr.Markdown("### 📊 訓練監控 (Loss 曲線)")
            gr.Markdown("每 5 秒自動刷新一次；也可以手動點擊「刷新」立即查看最新進度。")

            loss_plot = gr.Plot(label="G / D Loss 曲線")
            with gr.Row():
                btn_refresh_plot = gr.Button("🔄 刷新圖表", elem_id="btn_refresh")
                btn_load_snapshot = gr.Button("📥 載入最新訓練出的模型", elem_id="btn_load_snap")
            snapshot_status = gr.Textbox(label="模型載入狀態", interactive=False)

            # 每 5 秒自動刷新一次損失曲線
            loss_timer = gr.Timer(5)
            loss_timer.tick(fn=plot_training_curves, outputs=loss_plot)

    # === 事件綁定 ===

    inputs_gen = [mix, use_upscale, use_custom, s_a, s_b, truncation]
    inputs_vid = [duration, fps, use_upscale, use_custom, interp_curve, loop_mode, s_a, s_b, truncation]
    inputs_walk = [walk_frames, use_upscale, use_custom, interp_curve, loop_mode, s_a, s_b, truncation]

    # 反推 (含 Noise Reset)
    btn_proj.click(run_projection, inputs=[upload_a, upload_b, space_choice, lock_a, proj_steps],
                    outputs=[recon_a, recon_b, proj_status, use_custom])

    # 交換 (含 UI 更新)
    btn_swap.click(swap_b_to_a, inputs=[upload_b],
                    outputs=[recon_a, recon_b, proj_status, upload_a, upload_b, lock_a, out_mix_preview])

    tab_seed.select(disable_custom, None, use_custom)
    tab_proj.select(enable_custom, None, use_custom)

    btn_dl_a.click(download_recon_a, outputs=btn_dl_a)
    btn_dl_b.click(download_recon_b, outputs=btn_dl_b)

    mix.change(generate_image_wrapper, inputs_gen, out_mix_preview)
    btn_vid.click(generate_video_wrapper, inputs_vid, out_vid)
    btn_walk.click(generate_latent_walk_frames, inputs_walk, out_walk_gallery)
    btn_explore.click(
        generate_seed_explorer,
        inputs=[explorer_seed_base, explorer_seed_stride, explorer_samples, truncation, use_upscale],
        outputs=[out_explorer_gallery, explorer_status]
    )
    btn_rand_seed.click(randomize_seed_pair, outputs=[s_a, s_b])

    # 模型載入
    btn_load.click(load_model, inputs=[model_path_input], outputs=[load_status])
    btn_load_local.click(load_local_file, inputs=[model_file_input], outputs=[load_status])

    # 訓練 (拖曳 + 裁切 + 背景訓練 + Loss 監控)
    btn_process.click(process_uploaded_files, inputs=[dataset_files, target_res], outputs=[process_status])
    btn_process_zip.click(process_zip_upload, inputs=[dataset_zip_upload, target_res], outputs=[process_status])
    btn_process_folder.click(process_local_folder, inputs=[dataset_folder_path, target_res], outputs=[process_status])
    btn_train.click(start_training, inputs=[dataset_zip_path, resume_pkl, kimg_input, batch_input], outputs=[train_log])
    btn_stop.click(stop_training, outputs=[train_log])
    btn_refresh_plot.click(plot_training_curves, outputs=[loss_plot])
    btn_load_snapshot.click(load_latest_snapshot, outputs=[snapshot_status])

print("🚀 啟動旗艦全功能整合版 (Final v4.1 - Training Monitor + Latent Walk + Queue Fix)...")
# 開啟 queue()：這對透過 share=True 公開連結使用「圖片反推」這類長時間運算的功能非常重要。
# 沒有 queue 的話，長時間請求可能會被公開連結的反向代理逾時，
# 導致前端收到一個 HTML 錯誤頁面而非 JSON，出現
# "Could not parse server response: SyntaxError: Unexpected token '<'" 這類錯誤。
demo.queue(max_size=20)
demo.launch(share=True)
