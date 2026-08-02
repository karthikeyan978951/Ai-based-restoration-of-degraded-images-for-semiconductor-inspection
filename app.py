import os
import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
from model import SwinIRRestorer
from utils import load_config, save_image

st.set_page_config(page_title='Semiconductor Restoration', layout='wide')

page_style = """
<style>
body {
  background-color: #080b12;
}
.section-card {
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 24px;
  background: rgba(15, 22, 38, 0.95);
  padding: 2rem;
  box-shadow: 0 20px 45px rgba(0, 0, 0, 0.2);
}
.hero-title {
  color: #ffffff;
  font-size: 3rem;
  line-height: 1.05;
  margin-bottom: 0.5rem;
}
.hero-subtitle {
  color: #9aa5b9;
  font-size: 1.05rem;
  margin-bottom: 1.75rem;
}
.highlight-box {
  border-radius: 18px;
  background: rgba(79, 131, 255, 0.12);
  color: #dbe8ff;
  padding: 1rem 1.2rem;
  margin-bottom: 1.5rem;
}
.features-grid {
  display: grid;
  gap: 1.25rem;
  grid-template-columns: repeat(3, minmax(0, 1fr));
}
.feature-item {
  padding: 1.25rem;
  border-radius: 20px;
  background: rgba(255, 255, 255, 0.02);
  border: 1px solid rgba(255, 255, 255, 0.06);
}
.metric-box {
  padding: 1rem 1.25rem;
  border-radius: 18px;
  background: rgba(255, 255, 255, 0.03);
  text-align: center;
}
.metric-title {
  margin: 0;
  font-size: 1.8rem;
  color: #ffffff;
}
.metric-label {
  color: #9aa5b9;
}
</style>
"""

st.markdown(page_style, unsafe_allow_html=True)

st.markdown("""
<div class='section-card'>
  <div style='display: flex; flex-wrap: wrap; justify-content: space-between; gap: 1rem;'>
    <div style='max-width: 640px;'>
      <div class='highlight-box'>AI semiconductor image restoration with enhanced SwinIR.</div>
      <h1 class='hero-title'>Restore and preview degraded grayscale images in a sleek web UI.</h1>
      <p class='hero-subtitle'>Upload a sample, provide a checkpoint path, and generate a restored output with a modern, website-style interface.</p>
    </div>
    <div style='min-width: 260px;'>
      <div class='metric-box'>
        <p class='metric-title'>13M+</p>
        <p class='metric-label'>Model parameters</p>
      </div>
      <div class='metric-box' style='margin-top: 1rem;'>
        <p class='metric-title'>2×</p>
        <p class='metric-label'>Upscale factor</p>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

config = load_config('config.yaml')

st.markdown("""
<div class='section-card' style='margin-top: 1.75rem;'>
  <h2 style='margin-top: 0; color: #ffffff;'>Restore Image</h2>
  <p style='color: #9aa5b9; margin-bottom: 1.5rem;'>Use the form to upload a grayscale image and restore it with the model. Make sure your checkpoint file exists before restoring.</p>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    with st.form(key='restore_form'):
        uploaded_file = st.file_uploader('Upload an image', type=['png', 'jpg', 'jpeg', 'tif', 'tiff'])
        weights_path = st.text_input('Weights path', 'weights/model_best.pth')
        output_dir = st.text_input('Output directory', 'outputs/streamlit')
        run_button = st.form_submit_button('Restore Image')

with col2:
    st.markdown("""
    <div class='section-card'>
      <h3 style='margin-top: 0; color: #ffffff;'>Model configuration</h3>
      <p style='color: #9aa5b9;'>Current inference settings from config.yaml.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write({
        'model': config['model'],
        'dataset': {
            'img_size': config['dataset']['img_size'],
            'upscale': config['dataset']['upscale']
        }
    })

if run_button:
    if uploaded_file is None:
        st.error('Please upload an image first.')
    elif not os.path.exists(weights_path):
        st.error(f'Weights file not found: {weights_path}')
    else:
        device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
        model = SwinIRRestorer(**config['model']).to(device)
        checkpoint = torch.load(weights_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()

        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
        if img is None:
            st.error('Unable to read the uploaded image.')
        else:
            h, w = img.shape
            new_h = (h // 8) * 8
            new_w = (w // 8) * 8
            if new_h != h or new_w != w:
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

            img_input = np.expand_dims(img, axis=-1).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_input).permute(2, 0, 1).unsqueeze(0).to(device)
            img_tensor = (img_tensor - 0.5) / 0.5

            with torch.no_grad():
                sr = model(img_tensor)

            sr = sr[0].cpu().numpy().transpose(1, 2, 0)
            sr = np.clip((sr * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            if sr.shape[2] == 1:
                sr = sr[:, :, 0]

            os.makedirs(output_dir, exist_ok=True)
            save_path = os.path.join(output_dir, 'restored.png')
            cv2.imwrite(save_path, sr)

            st.success('Restoration complete!')
            st.image(Image.fromarray(sr), caption='Restored Image', use_column_width=True)
            st.markdown(f'**Saved to:** `{save_path}`')

st.markdown("""
<div class='section-card' style='margin-top: 2rem;'>
  <h2 style='margin-top: 0; color: #ffffff;'>Why this app?</h2>
  <div class='features-grid'>
    <div class='feature-item'><strong>Grayscale restoration</strong><p style='color: #9aa5b9;'>Built for single-channel semiconductor imagery.</p></div>
    <div class='feature-item'><strong>Transformer architecture</strong><p style='color: #9aa5b9;'>Enhanced SwinIR with CBAM and multiscale fusion.</p></div>
    <div class='feature-item'><strong>Local deployment</strong><p style='color: #9aa5b9;'>Run on your machine with minimal setup.</p></div>
  </div>
</div>
""", unsafe_allow_html=True)
