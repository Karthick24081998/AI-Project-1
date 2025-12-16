import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# --- பகுதி 1: தரவு உருவாக்குதல் (Phase 1: Data Generation) ---
# நமக்கு 1000+ வரிகள் மற்றும் 3 வகையான தரவுகள் (Features) தேவை.

def generate_data(n=1200):
    t = np.arange(0, n)
    
    # 1. Sine Wave (சீராக ஏறி இறங்கும் அலை வடிவம்)
    data1 = np.sin(0.02 * t) + np.random.normal(0, 0.1, n)
    
    # 2. Cosine Wave (மற்றொரு அலை வடிவம்)
    data2 = np.cos(0.02 * t) + np.random.normal(0, 0.1, n)
    
    # 3. Linear Trend (நேர்கோட்டில் உயரும் மதிப்பு + இரைச்சல்)
    data3 = 0.005 * t + np.random.normal(0, 0.05, n)
    
    # மூன்றையும் சேர்த்து ஒரு DataFrame ஆக மாற்றுகிறோம்
    df = pd.DataFrame({
        'Feature_1': data1,
        'Feature_2': data2,
        'Feature_3': data3
    })
    return df

# தரவை உருவாக்குதல்
df = generate_data()
print("தரவு வடிவம் (Shape):", df.shape) # வெளியீடு (1200, 3) ஆக இருக்க வேண்டும்
print(df.head())

# --- பகுதி 2: தரவு முன்செயலாக்கம் (Phase 2: Preprocessing) ---

# 1. Normalization (எல்லா எண்களையும் 0 முதல் 1-க்குள் மாற்றுதல்)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(df)

# 2. Train - Test Split (முதல் 80% பயிற்சிக்கு, மீதி 20% சோதனைக்கு)
train_size = int(len(scaled_data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

# 3. Sequence Generation (Windowing)
# கடந்த 50 நாட்களை வைத்து, 51-வது நாளைக் கணிக்கப் போகிறோம்.
def create_sequences(data, seq_length):
    X = []
    y = []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length]) # உள்ளீடு (Input Window)
        y.append(data[i+seq_length])   # வெளியீடு (Target / Prediction)
    return np.array(X), np.array(y)

SEQ_LENGTH = 50

# பயிற்சி மற்றும் சோதனைத் தரவுகளை வரிசைகளாக மாற்றுதல்
X_train, y_train = create_sequences(train_data, SEQ_LENGTH)
X_test, y_test = create_sequences(test_data, SEQ_LENGTH)

print("\n--- தயார் செய்யப்பட்ட தரவுகள் ---")
print("X_train வடிவம்:", X_train.shape) # (மாதிரிகள், 50, 3)
print("y_train வடிவம்:", y_train.shape) # (மாதிரிகள், 3)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

# --- பகுதி 3: LSTM மாடல் உருவாக்கம் (Phase 3: Build Baseline LSTM) ---

# 1. மாடலை வடிவமைத்தல் (Define Architecture)
model = Sequential()

# LSTM லேயர்: 64 நியூரான்கள்.
# input_shape=(50, 3) -> நாம் உருவாக்கிய Sequence Length மற்றும் Features
model.add(LSTM(64, activation='relu', input_shape=(X_train.shape[1], X_train.shape[2])))

# வெளியீட்டு லேயர் (Output Layer)
# நமக்கு 3 மதிப்புகள் விடையாக வேண்டும் (Feature 1, 2, 3), எனவே Dense(3)
model.add(Dense(3))

# 2. மாடலைத் தொகுத்தல் (Compile)
# Optimizer: 'adam' (சிறந்த கற்றல் முறை)
# Loss: 'mse' (Mean Squared Error - பிழையைக் குறைக்கும் முறை)
model.compile(optimizer='adam', loss='mse')

# மாடலின் சுருக்கம் (Summary)
model.summary()

# 3. மாடலுக்குப் பயிற்சி அளித்தல் (Training)
# epochs=20: மொத்தத் தரவையும் 20 முறை படித்துப் பார்க்கும்.
print("\n--- பயிற்சி தொடங்குகிறது (Training Started) ---")
history = model.fit(X_train, y_train, 
                    epochs=20, 
                    batch_size=32, 
                    validation_split=0.1, 
                    verbose=1)

# 4. கற்றல் வரைபடம் (Plot Training History)
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Error (Loss) over Time')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.show()

from tensorflow.keras.layers import Layer, Input, Dense, LSTM, Multiply, Flatten, Activation, Permute, RepeatVector, Lambda
from tensorflow.keras.models import Model
import tensorflow.keras.backend as K

# --- பகுதி 4: Attention மாடல் உருவாக்கம் (Phase 4: Attention LSTM) ---

# படி 1: உள்ளீடு (Input)
inputs = Input(shape=(X_train.shape[1], X_train.shape[2])) # (50, 3)

# படி 2: LSTM லேயர்
# முக்கியம்: return_sequences=True கொடுக்க வேண்டும். 
# அப்போதுதான் எல்லா நாட்களின் முடிவுகளையும் Attention லேயரால் பார்க்க முடியும்.
lstm_out = LSTM(64, return_sequences=True)(inputs)

# படி 3: Attention Mechanism (கவன ஈர்ப்புப் பகுதி)
# இது ஒவ்வொரு நாளுக்கும் ஒரு மதிப்பெண் (Score) கொடுக்கும்.
attention = Dense(1, activation='tanh')(lstm_out) 
attention = Flatten()(attention)
attention = Activation('softmax')(attention) # மதிப்பெண்களை 0-1 க்கும் இடைப்பட்ட எடையாக மாற்றும்.
attention = RepeatVector(64)(attention)
attention = Permute([2, 1])(attention)

# படி 4: LSTM வெளியீட்டையும் Attention எடையையும் பெருக்குதல்
sent_representation = Multiply()([lstm_out, attention])
sent_representation = Lambda(lambda x: K.sum(x, axis=1))(sent_representation)

# படி 5: இறுதி வெளியீடு (Output)
output = Dense(3)(sent_representation)

# மாடலை உருவாக்குதல்
attention_model = Model(inputs=inputs, outputs=output)

# மாடலைத் தொகுத்தல் (Compile)
attention_model.compile(optimizer='adam', loss='mse')

# மாடலின் சுருக்கம்
print(attention_model.summary())

# --- பயிற்சியைத் தொடங்குதல் (Training) ---
print("\n--- Attention மாடல் பயிற்சி தொடங்குகிறது ---")
history_att = attention_model.fit(X_train, y_train, 
                                  epochs=20, 
                                  batch_size=32, 
                                  validation_split=0.1, 
                                  verbose=1)

# வரைபடம் (Comparison Graph)
plt.figure(figsize=(10, 5))
plt.plot(history.history['val_loss'], label='Simple LSTM Loss', linestyle='--')
plt.plot(history_att.history['val_loss'], label='Attention LSTM Loss', linewidth=2)
plt.title('Simple LSTM vs Attention LSTM')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.show()

from sklearn.metrics import mean_squared_error, mean_absolute_error
import math

# 1. கணிப்புகளை உருவாக்குதல் (Make Predictions)
pred_baseline = model.predict(X_test)
pred_attention = attention_model.predict(X_test)

# 2. பழைய நிலைக்கு மாற்றுதல் (Inverse Transform)
# நாம் முன்பு செய்த Normalization-ஐ ரத்து செய்து உண்மையான மதிப்புகளைப் பெறுகிறோம்.
y_test_actual = scaler.inverse_transform(y_test)
pred_baseline_actual = scaler.inverse_transform(pred_baseline)
pred_attention_actual = scaler.inverse_transform(pred_attention)

# 3. பிழைகளைக் கணக்கிடுதல் (Calculate Error Metrics)
def calculate_metrics(y_true, y_pred, model_name):
    # RMSE (Root Mean Squared Error)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    # MAE (Mean Absolute Error)
    mae = mean_absolute_error(y_true, y_pred)
    # MAPE (Mean Absolute Percentage Error)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    print(f"--- {model_name} Results ---")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"MAPE: {mape:.2f}%")
    print("-" * 30)

print("\n--- மாடல் ஒப்பீடு (Model Comparison) ---")
calculate_metrics(y_test_actual, pred_baseline_actual, "Baseline LSTM")
calculate_metrics(y_test_actual, pred_attention_actual, "Attention LSTM")

# 4. வரைபடத்தில் ஒப்பிடுதல் (Visual Comparison)
# தெளிவுக்காக முதல் 100 மாதிரிகளை மட்டும் வரைபடத்தில் காட்டுகிறோம்.
plt.figure(figsize=(15, 6))

# Feature 1-ஐ மட்டும் எடுத்து ஒப்பிடுவோம்
plt.plot(y_test_actual[:100, 0], label='Actual Data (உண்மை)', color='black', linewidth=2)
plt.plot(pred_baseline_actual[:100, 0], label='Baseline LSTM', linestyle='--', color='red')
plt.plot(pred_attention_actual[:100, 0], label='Attention LSTM', linestyle='-', color='green', linewidth=2)

plt.title('Comparison: Actual vs LSTM vs Attention LSTM')
plt.legend()
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def run_sarima_baseline(train_data, test_data, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
    """
    Runs a SARIMA model on the provided training data and validates on test data.
    
    Parameters:
    - train_data: pandas Series containing the training time series.
    - test_data: pandas Series containing the testing time series.
    - order: The (p,d,q) order of the model.
    - seasonal_order: The (P,D,Q,s) order of the seasonal component.
    """
    print("Fitting SARIMA model...")
    
    # Initialize and fit the model
    model = SARIMAX(train_data, 
                    order=order, 
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False, 
                    enforce_invertibility=False)
    
    sarima_fit = model.fit(disp=False)
    
    # Make predictions
    start_index = len(train_data)
    end_index = len(train_data) + len(test_data) - 1
    predictions = sarima_fit.predict(start=start_index, end=end_index, dynamic=False)
    
    # Calculate Error Metrics
    rmse = np.sqrt(mean_squared_error(test_data, predictions))
    mae = mean_absolute_error(test_data, predictions)
    
    print(f"SARIMA Baseline Performance - RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
    # Plotting results
    plt.figure(figsize=(10, 6))
    plt.plot(test_data.index, test_data, label='Actual Data')
    plt.plot(test_data.index, predictions, color='red', label='SARIMA Predictions')
    plt.title('SARIMA Baseline Forecast')
    plt.legend()
    plt.show()

    return sarima_fit
    import seaborn as sns
import matplotlib.pyplot as plt

def plot_attention_weights(attention_weights, input_sequence, time_steps_labels=None):
    """
    Plots a heatmap of attention weights.
    
    Parameters:
    - attention_weights: A numpy array of shape (1, time_steps) or similar 
                         that sums to 1.
    - input_sequence: The actual input values corresponding to the weights 
                      (for reference).
    """
    
    # Ensure weights are 1D for plotting
    weights_flat = attention_weights.flatten()
    
    plt.figure(figsize=(12, 4))
    
    # Create the heatmap
    # We reshape to (1, -1) because heatmap expects a 2D matrix
    sns.heatmap(weights_flat.reshape(1, -1), 
                cmap='viridis', 
                annot=True, # Show the numeric weight values
                fmt=".2f",
                xticklabels=time_steps_labels if time_steps_labels else range(len(weights_flat)),
                yticklabels=['Attention Weight'])
    
    plt.title("Attention Weights Analysis (Where the model looked)")
    plt.xlabel("Time Step (Input Sequence)")
    plt.show()

# Example Usage:
# If your model returns [prediction, weights]
# pred, weights = model.predict(sample_input)
# plot_attention_weights(weights, sample_input)


