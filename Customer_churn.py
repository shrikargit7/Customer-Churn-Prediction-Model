from tkinter import Button, Entry, Label, StringVar, Tk, messagebox, ttk
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# --- 1. Model Training and Setup ---

# IMPORTANT: You must have a file named 'CleanedWA_Fn-UseC_-Telco-Customer-Churn.csv' in the same directory.
# If you run into a 'segmentation fault', it is typically due to an environment issue (e.g., incompatible library versions).
# Try running this in a new, clean virtual environment.

try:
    # Load the dataset
    data = pd.read_csv('/Users/shrikarchoudhary/Downloads/PROJECTS/Python_files/Customer_churn/WA_Fn-UseC_-Telco-Customer-Churn.csv')

    # Select necessary columns and preprocess the data
    data = data[['gender', 'tenure', 'InternetService', 'Contract', 'PaymentMethod', 'Churn']].copy()
    
    # Map categorical variables to numerical values (matching original script)
    data['gender'] = data['gender'].map({'Female': 0, 'Male': 1})
    data['InternetService'] = data['InternetService'].map({'DSL': 0, 'Fiber optic': 1, 'No': 2})
    data['Contract'] = data['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
    
    # Use the full payment method strings for initial data loading
    data['PaymentMethod'] = data['PaymentMethod'].map({
        'Electronic check': 0, 
        'Mailed check': 1, 
        'Bank transfer (automatic)': 2, 
        'Credit card (automatic)': 3
    })

    # Handle potential missing values (if any were introduced by mapping)
    data.dropna(inplace=True)

    # Encode the Churn column ('Yes' -> 1, 'No' -> 0)
    label_encoder = LabelEncoder()
    data['Churn'] = label_encoder.fit_transform(data['Churn'])

    # Split the data into features and target
    X = data.drop('Churn', axis=1)
    y = data['Churn']

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Build the TensorFlow model
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(32, activation='relu', input_shape=(X_train.shape[1],)),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')  # Sigmoid for binary classification
    ])

    # Compile the model
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', 'mae', tf.keras.metrics.AUC()])

    # Define early stopping callback
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10)

    # Train the model (Suppressing output for cleaner console)
    print("Training model... (This may take a moment)")
    model.fit(X_train, y_train, epochs=100, batch_size=64, validation_split=0.1, callbacks=[early_stop], verbose=0)
    print("Model training complete.")
    
    # Initial Evaluation
    loss, accuracy, mae, auc = model.evaluate(X_test, y_test, verbose=0)
    print(f'\n--- Model Test Performance (Initial) ---')
    print(f'Test Accuracy: {accuracy:.4f}')
    print(f'Test AUC: {auc:.4f}')
    
except FileNotFoundError:
    print("Error: The file 'CleanedWA_Fn-UseC_-Telco-Customer-Churn.csv' was not found.")
    exit()
except Exception as e:
    print(f"An error occurred during model setup/training: {e}")
    print("If this is the segmentation fault, try running in a new virtual environment.")
    exit()


# --- 2. Prediction Functions and Tkinter GUI ---

def preprocess_user_input(gender, tenure, internet_service, contract, payment_method):
    """Converts user input strings into a DataFrame ready for scaling."""
    # Note: Using shorter strings for payment method input to match Tkinter dropdowns
    user_data = pd.DataFrame({
        'gender': [gender],
        'tenure': [tenure],
        'InternetService': [internet_service],
        'Contract': [contract],
        'PaymentMethod': [payment_method]
    }, index=[0])

    # Map categorical variables to binary values
    user_data['gender'] = user_data['gender'].map({'Male': 1, 'Female': 0})
    user_data['InternetService'] = user_data['InternetService'].map({'DSL': 0, 'Fiber optic': 1, 'No': 2})
    user_data['Contract'] = user_data['Contract'].map({'Month-to-month': 0, 'One year': 1, 'Two year': 2})
    
    # Map input values ('Bank transfer', 'Credit card') to the correct numerical codes (2, 3)
    user_data['PaymentMethod'] = user_data['PaymentMethod'].map({
        'Electronic check': 0, 
        'Mailed check': 1, 
        'Bank transfer': 2,    # Maps the Tkinter dropdown value to numerical code 2
        'Credit card': 3       # Maps the Tkinter dropdown value to numerical code 3
    })
    
    return user_data.astype(float)


def predict_churn():
    """Handles user input, prediction, and result display."""
    try:
        # 1. Get and Validate User Input
        gender = gender_var.get()
        tenure_str = tenure_var.get()
        internet_service = internet_var.get()
        contract = contract_var.get()
        payment_method = payment_var.get()

        if not all([tenure_str, gender, internet_service, contract, payment_method]):
            raise ValueError("All input fields must be selected or filled.")
        
        tenure = int(tenure_str)
        if tenure <= 0:
             raise ValueError("Tenure must be a positive number of months.")
        
        # 2. Preprocess the user input
        user_data = preprocess_user_input(gender, tenure, internet_service, contract, payment_method)

        # Check for NaN values resulting from incorrect mapping/input
        if user_data.isnull().values.any():
            raise ValueError("Invalid selection detected. Please ensure all dropdowns are properly selected.")
        
        # 3. Scale the user input
        user_data_scaled = scaler.transform(user_data)

        # 4. Make the churn prediction
        churn_prob = model.predict(user_data_scaled, verbose=0)[0][0]

        # 5. Determine prediction and confidence score
        churn_prediction = 'Yes' if churn_prob >= 0.5 else 'No'
        confidence_score = churn_prob if churn_prediction == 'Yes' else 1 - churn_prob
        
        # 6. Calculate Test Metrics on the holdout set
        y_pred = model.predict(X_test, verbose=0)
        y_pred_class = (y_pred >= 0.5).astype(int)

        # Since the model is optimized for AUC/Accuracy (classification), we use classification-friendly metrics here
        mae = mean_absolute_error(y_test, y_pred_class)
        mse = mean_squared_error(y_test, y_pred_class)
        r2 = r2_score(y_test, y_pred_class)
   
        # 7. Display the prediction result
        message = (
            f"--- Customer Prediction ---\n"
            f"Predicted Churn: {churn_prediction}\n"
            f"Confidence Score: {confidence_score:.2f}\n\n"
            f"--- Test Set Metrics (Classification) ---\n"
            f"Mean Absolute Error (MAE): {mae:.4f}\n"
            f"Mean Squared Error (MSE): {mse:.4f}\n"
            #f"R-Squared (R2): {r2:.4f}\n"
            f"(Note: These classification metrics show the model's overall performance on unseen data.)"
        )

        messagebox.showinfo('Churn Prediction Results', message)

    except ValueError as ve:
        messagebox.showerror("Input Error", str(ve))
    except Exception as e:
        messagebox.showerror("Prediction Error", f"An unexpected error occurred: {e}")

# Create the Tkinter window
window = Tk()
window.title('Churn Prediction')
window.geometry('350x300') # Set a fixed size for better appearance
window.resizable(False, False)

# Configure style for better aesthetics
style = ttk.Style(window)
style.configure('TLabel', font=('Inter', 10))
style.configure('TButton', font=('Inter', 10, 'bold'), padding=5)
style.configure('TCombobox', font=('Inter', 10))

# Create input fields and labels
frame = ttk.Frame(window, padding="10 10 10 10")
frame.grid(row=0, column=0, sticky="nsew")

row_idx = 0

# Gender
ttk.Label(frame, text='Gender:').grid(row=row_idx, column=0, sticky='w', pady=5)
gender_var = StringVar()
gender_dropdown = ttk.Combobox(frame, textvariable=gender_var, values=['Male', 'Female'], state='readonly')
gender_dropdown.grid(row=row_idx, column=1, sticky='ew', padx=10)
gender_dropdown.set('Male') # Default value
row_idx += 1

# Tenure
ttk.Label(frame, text='Tenure (months):').grid(row=row_idx, column=0, sticky='w', pady=5)
tenure_var = StringVar(value='12') # Default value
ttk.Entry(frame, textvariable=tenure_var).grid(row=row_idx, column=1, sticky='ew', padx=10)
row_idx += 1

# Internet Service
ttk.Label(frame, text='Internet Service:').grid(row=row_idx, column=0, sticky='w', pady=5)
internet_var = StringVar()
internet_dropdown = ttk.Combobox(frame, textvariable=internet_var, values=['DSL', 'Fiber optic', 'No'], state='readonly')
internet_dropdown.grid(row=row_idx, column=1, sticky='ew', padx=10)
internet_dropdown.set('DSL') # Default value
row_idx += 1

# Contract
ttk.Label(frame, text='Contract:').grid(row=row_idx, column=0, sticky='w', pady=5)
contract_var = StringVar()
contract_dropdown = ttk.Combobox(frame, textvariable=contract_var, values=['Month-to-month', 'One year', 'Two year'], state='readonly')
contract_dropdown.grid(row=row_idx, column=1, sticky='ew', padx=10)
contract_dropdown.set('Month-to-month') # Default value
row_idx += 1

# Payment Method
ttk.Label(frame, text='Payment Method:').grid(row=row_idx, column=0, sticky='w', pady=5)
payment_var = StringVar()
# Using shorter names for Tkinter display: 'Bank transfer' and 'Credit card'
payment_dropdown = ttk.Combobox(frame, textvariable=payment_var, values=['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], state='readonly')
payment_dropdown.grid(row=row_idx, column=1, sticky='ew', padx=10)
payment_dropdown.set('Electronic check') # Default value
row_idx += 1

# Create the predict button
ttk.Button(frame, text='Predict Churn Risk', command=predict_churn).grid(row=row_idx, column=0, columnspan=2, pady=20, sticky='ew')

# Configure grid column weights for frame
frame.columnconfigure(1, weight=1)

# Run the Tkinter event loop
window.mainloop()
