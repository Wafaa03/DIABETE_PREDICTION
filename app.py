
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy
#from flask_wtf.csrf import CSRFProtect
import pickle
import numpy as np 
import os
from datetime import datetime
import joblib
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from io import BytesIO
from flask_mail import Mail, Message
from dotenv import load_dotenv


app = Flask(__name__)
#csrf = CSRFProtect(app)
load_dotenv()



app.config['MAIL_SERVER'] = 'smtp.sendgrid.net'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USERNAME'] = 'apikey'  # Mot-clé fixe
# Replace with actual SendGrid API key (should start with SG.)
app.config['MAIL_PASSWORD'] = os.getenv('SENDGRID_API_KEY')  # Store key in .env # Votre clé API réelle
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_DEFAULT_SENDER'] = 'pre952542@gmail.com'
app.config['MAIL_SUPPRESS_SEND'] = False
app.config['MAIL_DEBUG'] = True
mail = Mail(app)

# Configuration
app.secret_key = '1234'  # Change this for production!
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False  # Fixed typo in config name
db = SQLAlchemy(app)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    diagnosis_year = db.Column(db.Integer)
    last_updated = db.Column(db.DateTime)

model_path = os.path.join('ml_model', 'diabetes_model.pkl')
scaler_path = os.path.join('ml_model', 'scaler.pkl')



model = joblib.load(model_path)
scaler = joblib.load(scaler_path)


# Create tables (run once)
with app.app_context():
    db.create_all()

@app.route('/')
def home():
    if 'username' in session:
        return render_template('confirm_form.html')
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            session['username'] = username
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        
        flash('Invalid username or password', 'error')
        return redirect(url_for('login'))
    
    return render_template('login.html')



@app.route('/test-email')
def test_email():
    try:
        msg = Message(
            subject="SendGrid Test Email",
            recipients=["wafaaafriade03@gmail.com"],  # CHANGE THIS
            body="This is a test email from Flask",
            sender=app.config['MAIL_DEFAULT_SENDER']
        )
        mail.send(msg)
        
        # Print debug info
        print("=== Email Debug Info ===")
        print(f"SMTP Server: {app.config['MAIL_SERVER']}:{app.config['MAIL_PORT']}")
        print(f"Username: {app.config['MAIL_USERNAME']}")
        print(f"Using API Key: {app.config['MAIL_PASSWORD'][:3]}...{app.config['MAIL_PASSWORD'][-3:]}")
        
        return "Email sent successfully!"
    except Exception as e:
        print(f"!!! Email Failed: {str(e)}")  # Check your Flask console
        return f"Failed to send email: {str(e)}"

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')  # Get email from form
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Validation
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return redirect(url_for('register'))
        
        if User.query.filter_by(email=email).first():
            flash('Email already exists', 'error')
            return redirect(url_for('register'))
        
        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return redirect(url_for('register'))
        
        if len(password) < 8:
            flash('Password must be at least 8 characters', 'error')
            return redirect(url_for('register'))
        
        # Create new user
        new_user = User(
            username=username,
            email=email,
            password_hash=generate_password_hash(password)
        )
        
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))




@app.route('/diabetes-form', methods=['GET', 'POST'])
def diabetes_form():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        # Handle form submission
        user = User.query.filter_by(username=session['username']).first()
        user.diabetes_type = request.form.get('diabetes_type')
        user.diagnosis_year = request.form.get('diagnosis_year')
        user.last_updated = datetime.now()
        db.session.commit()
        
        flash('Form submitted successfully!', 'success')
        return redirect(url_for('home'))
    
    return render_template('diabetes_form.html')




    

@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    try:
        # Get and validate prediction data
        form_data = {
            'pregnancies': float(request.form.get('pregnancies')),
            'glucose': float(request.form.get('glucose')),
            'bloodpressure': float(request.form.get('bloodpressure')),
            'skinthickness': float(request.form.get('skinthickness')),
            'insulin': float(request.form.get('insulin')),
            'bmi': float(request.form.get('bmi')),
            'diabetespedigreefunction': float(request.form.get('diabetespedigreefunction')),
            'age': float(request.form.get('age'))
        }
        
        # Make prediction
        features = np.array([[
            form_data['pregnancies'],
            form_data['glucose'],
            form_data['bloodpressure'],
            form_data['skinthickness'],
            form_data['insulin'],
            form_data['bmi'],
            form_data['diabetespedigreefunction'],
            form_data['age']
        ]])
        
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)
        probability = model.predict_proba(scaled_features)[0][1] * 100
        
        user = User.query.filter_by(username=session['username']).first()
        user.last_updated = datetime.now()
        db.session.commit()
        
        send_prediction_email(user.email, form_data, prediction[0], probability)

        return render_template('result.html', 
                            result="Diabetic" if prediction[0] == 1 else "Not Diabetic",
                            probability=round(probability, 2),
                            form_data=form_data)
    
    except Exception as e:
        flash(f'Prediction error: {str(e)}', 'error')
        return redirect(url_for('diabetes_form'))




# Add this new route to your app.py
@app.route('/generate-pdf', methods=['POST'])
def generate_pdf():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    try:
        # Get the data from the form submission (same as predict route)
        form_data = {
            'pregnancies': float(request.form.get('pregnancies')),
            'glucose': float(request.form.get('glucose')),
            'bloodpressure': float(request.form.get('bloodpressure')),
            'skinthickness': float(request.form.get('skinthickness')),
            'insulin': float(request.form.get('insulin')),
            'bmi': float(request.form.get('bmi')),
            'diabetespedigreefunction': float(request.form.get('diabetespedigreefunction')),
            'age': float(request.form.get('age')),
            'result': request.form.get('result'),
            'probability': request.form.get('probability')
        }
        
        # Create a PDF in memory
        buffer = BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        
        # Add content to PDF
        p.setFont("Helvetica-Bold", 16)
        p.drawString(100, 750, "Diabetes Prediction Results")
        p.setFont("Helvetica", 12)
        
        # User info
        p.drawString(100, 700, f"Username: {session['username']}")
        p.drawString(100, 680, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Results
        p.setFont("Helvetica-Bold", 14)
        p.drawString(100, 650, "Prediction Results:")
        p.setFont("Helvetica", 12)
        p.drawString(100, 630, f"Prediction: {form_data['result']}")
        p.drawString(100, 610, f"Probability: {form_data['probability']}%")
        
        # Input data
        p.setFont("Helvetica-Bold", 14)
        p.drawString(100, 580, "Input Data:")
        p.setFont("Helvetica", 12)
        
        y_position = 560
        for key, value in form_data.items():
            if key not in ['result', 'probability']:
                p.drawString(100, y_position, f"{key.title().replace('_', ' ')}: {value}")
                y_position -= 20
        
        # Save the PDF
        p.showPage()
        p.save()
        
        # File response
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name="diabetes_prediction_results.pdf", mimetype='application/pdf')
    
    except Exception as e:
        flash(f'PDF generation error: {str(e)}', 'error')
        return redirect(url_for('predict'))

def send_prediction_email(recipient, form_data, prediction, probability):
    try:
        # Create the email message
        result = "Diabetic" if prediction == 1 else "Not Diabetic"
        
        msg = Message(
            subject="Your Diabetes Prediction Results",
            recipients=[recipient],
            html=f"""
            <h1>Diabetes Prediction Results</h1>
            <p><strong>Prediction:</strong> {result}</p>
            <p><strong>Probability:</strong> {probability:.2f}%</p>
            
            <h2>Your Input Data:</h2>
            <table>
                <tr><td><strong>Pregnancies:</strong></td><td>{form_data['pregnancies']}</td></tr>
                <tr><td><strong>Glucose:</strong></td><td>{form_data['glucose']}</td></tr>
                <tr><td><strong>Blood Pressure:</strong></td><td>{form_data['bloodpressure']}</td></tr>
                <tr><td><strong>Skin Thickness:</strong></td><td>{form_data['skinthickness']}</td></tr>
                <tr><td><strong>Insulin:</strong></td><td>{form_data['insulin']}</td></tr>
                <tr><td><strong>BMI:</strong></td><td>{form_data['bmi']}</td></tr>
                <tr><td><strong>Diabetes Pedigree:</strong></td><td>{form_data['diabetespedigreefunction']}</td></tr>
                <tr><td><strong>Age:</strong></td><td>{form_data['age']}</td></tr>
            </table>
            
            <p>Thank you for using our diabetes prediction service.</p>
            """
        )
        
        # Send the email
        mail.send(msg)
        
    except Exception as e:
        # You might want to log this error in production
        print(f"Failed to send email: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)  # This should be at the very end