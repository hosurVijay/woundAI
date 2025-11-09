from flask import Flask, render_template, request, redirect, url_for, flash
import os
from werkzeug.utils import secure_filename
from datetime import datetime
import uuid

# Import the analysis function from your test_model
from src.test_model import analyze_wound_image

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'

# Configuration
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            flash('No file selected')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            try:
                # Save file with secure filename
                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{timestamp}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                
                print(f"📁 File saved: {filepath}")
                
                # Run analysis
                results = analyze_wound_image(filepath)
                
                if results is None:
                    flash('Error analyzing image. Please try again.')
                    return redirect(request.url)
                
                # Add additional data for template
                results['uploaded_filename'] = filename
                results['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                results['analysis_id'] = str(uuid.uuid4())[:8]
                
                # Generate filenames for mask and overlay
                base_name = os.path.splitext(filename)[0]
                results['mask_filename'] = f"{base_name}_mask.png"
                results['overlay_filename'] = f"{base_name}_overlay.png"
                
                patient_id = request.form.get('patient_id', '').strip()
                results['patient_id'] = patient_id
                
                return render_template('result.html', results=results)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                flash(f'Error processing file: {str(e)}')
                return redirect(request.url)
        else:
            flash('Invalid file type. Please upload PNG, JPG, JPEG, BMP, or TIFF files.')
            return redirect(request.url)
    
    return render_template('index.html')

@app.errorhandler(413)
def too_large(e):
    flash('File too large. Maximum size is 16MB.')
    return redirect(url_for('index'))

if __name__ == '__main__':
    print("🚀 Starting Wound Analyzer...")
    print(f"📁 Upload folder: {UPLOAD_FOLDER}")
    print(f"📁 Output folder: {OUTPUT_FOLDER}")
    print("🌐 Access at: http://localhost:5000")
    
    app.run(debug=True, port=5000)