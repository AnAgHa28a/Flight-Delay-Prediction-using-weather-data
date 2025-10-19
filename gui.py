# FLIGHT DELAY PREDICTOR APPLICATION
# Compares predictions from the ANN and the superior Random Forest model
# using 15 pre-departure features.

import tkinter as tk
from tkinter import messagebox
import numpy as np
import pickle
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
import os

# --- Model Loading ---
# Note: This script requires the following files to be present in the same directory:
# 1. flight_delay_ann_model.keras (Trained Keras ANN model)
# 2. flight_delay_rf_model.pkl (Trained Random Forest model, pickled)
# 3. scaler.pkl (Fitted StandardScaler object)

try:
    # Load ANN Model and Scaler (needed for ANN prediction)
    ann_model = tf.keras.models.load_model('flight_delay_ann_model.keras')
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✓ ANN Model and Scaler loaded successfully.")

    # Load Random Forest Model
    with open('flight_delay_rf_model.pkl', 'rb') as f:
        rf_model = pickle.load(f)
    print("✓ Random Forest Model loaded successfully.")

except FileNotFoundError as e:
    # Print clear error message if models are missing
    print(f"Error: Required file not found. Please ensure all model files are saved in the current directory.")
    print(f"Missing file: {e.filename}")
    # Using a flag to exit gracefully in the app logic
    if 'root' not in locals():
        class ModelLoadError(Exception): pass
        raise ModelLoadError(f"Missing model file: {e.filename}")

except Exception as e:
    print(f"An unexpected error occurred during model loading: {e}")
    if 'root' not in locals():
        class ModelLoadError(Exception): pass
        raise ModelLoadError(f"Unexpected loading error: {e}")

# --- Prediction Logic ---

def predict_delay():
    """
    Gathers inputs, performs prediction using both models, and displays results.
    """
    # 1. Gather Inputs (15 Features)
    try:
        # NOTE: Dep_Delay is correctly removed from the input features to prevent data leakage.
        features = [
            float(entries_dict['entry_tavg'].get()),
            float(entries_dict['entry_tmin'].get()),
            float(entries_dict['entry_tmax'].get()),
            float(entries_dict['entry_prcp'].get()),
            float(entries_dict['entry_snow'].get()),
            float(entries_dict['entry_wdir'].get()),
            float(entries_dict['entry_wspd'].get()),
            float(entries_dict['entry_pres'].get()),
            float(entries_dict['entry_day'].get()),
            float(entries_dict['entry_dur'].get()),
            float(entries_dict['entry_car'].get()),
            float(entries_dict['entry_nas'].get()),
            float(entries_dict['entry_sec'].get()),
            float(entries_dict['entry_last'].get()),
            float(entries_dict['entry_age'].get()),
        ]
        
    except ValueError:
        messagebox.showerror("Input Error", "Please ensure all fields contain valid numerical values.")
        return

    data = np.array(features).reshape(1, -1)

    # 2. ANN Prediction
    try:
        data_scaled = scaler.transform(data)
        raw_ann_prediction = ann_model.predict(data_scaled, verbose=0)[0][0]
        # Restrict prediction to a minimum of 0 minutes (no early arrivals shown)
        ann_prediction = max(0, raw_ann_prediction) 
    except Exception as e:
        ann_prediction = np.nan # Use NaN if prediction fails

    # 3. Random Forest Prediction
    try:
        # RF does not require scaling
        rf_prediction = rf_model.predict(data)[0]
        # RF prediction is also restricted to a minimum of 0 minutes
        rf_prediction = max(0, rf_prediction)
    except Exception as e:
        rf_prediction = np.nan # Use NaN if prediction fails

    # 4. Display Results
    if np.isnan(ann_prediction) and np.isnan(rf_prediction):
        messagebox.showerror("Prediction Error", "Could not generate prediction from either model.")
    else:
        results_message = (
            "ESTIMATED FLIGHT DELAY (Pre-Departure)\n"
            "--------------------------------------------------\n"
            f"ANN Model (R²: 0.8555): {ann_prediction:.2f} minutes\n"
            f"Random Forest (R²: 0.8744): {rf_prediction:.2f} minutes"
        )
        messagebox.showinfo("Prediction Comparison", results_message)


# --- GUI Setup ---

root = tk.Tk()
root.title("Flight Delay Predictor - Model Comparison")
# root.geometry("550x550") # Removed fixed size
# root.resizable(False, False) # Removed fixed size

# Main frame for padding
main_frame = tk.Frame(root, padx=20, pady=10)
main_frame.pack(fill='both', expand=True)

labels_info = [
    ("WEATHER MEASUREMENTS:", None),
    ("Avg Temperature (°C)", "entry_tavg"),
    ("Min Temperature (°C)", "entry_tmin"),
    ("Max Temperature (°C)", "entry_tmax"),
    ("Precipitation (mm)", "entry_prcp"),
    ("Snowfall (mm)", "entry_snow"),
    ("Wind Direction (°)", "entry_wdir"),
    ("Wind Speed (km/h)", "entry_wspd"),
    ("Pressure (hPa)", "entry_pres"),
    ("", None),
    ("OPERATIONAL FACTORS:", None),
    ("Day Of Week (1-7)", "entry_day"),
    ("Flight Duration (min)", "entry_dur"), 
    ("Carrier Delay (0/1)", "entry_car"),
    ("NAS Delay (0/1)", "entry_nas"),
    ("Security Delay (0/1)", "entry_sec"),
    ("Last Aircraft Delay (0/1)", "entry_last"),
    ("Aircraft Age (years)", "entry_age"),
]

row_counter = 0
entries_dict = {}

# Layout Loop
for label_text, var_name in labels_info:
    if var_name is None:
        if label_text:
            # Section Header
            tk.Label(main_frame, text=label_text, font=("Arial", 10, "bold"), fg='#047857').grid(
                row=row_counter, column=0, columnspan=2, pady=(15, 5), sticky='w')
        row_counter += 1
    else:
        # Input Field
        tk.Label(main_frame, text=label_text, anchor='w').grid(
            row=row_counter, column=0, padx=10, pady=2, sticky='w')
        
        entry = tk.Entry(main_frame, width=20, relief=tk.FLAT, borderwidth=2)
        entry.grid(row=row_counter, column=1, padx=10, pady=2, sticky='ew')
        entries_dict[var_name] = entry
        row_counter += 1

# Button
tk.Button(main_frame, text="Predict Delay", command=predict_delay, 
          bg='#047857', fg='white', activebackground='#059669', padx=20, pady=10, 
          font=("Arial", 12, "bold"), relief=tk.RAISED, borderwidth=3).grid(
          row=row_counter, column=0, columnspan=2, pady=20)

root.mainloop()
