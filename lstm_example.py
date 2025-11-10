import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# 1. Generate sample sine-wave data
def generate_data():
    x = np.linspace(0, 100, 500)
    y = np.sin(x)
    return y

data = generate_data()
scaler = MinMaxScaler(feature_range=(0, 1))
data = scaler.fit_transform(data.reshape(-1, 1))

# 2. Prepare data for LSTM (window of 10 steps)
look_back = 10
X, Y = [], []
for i in range(len(data) - look_back):
    X.append(data[i:i+look_back])
    Y.append(data[i+look_back])
X, Y = np.array(X), np.array(Y)

# 3. Build the LSTM model
model = Sequential([
    LSTM(50, activation='tanh', input_shape=(look_back, 1)),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# 4. Train the model
history = model.fit(X, Y, epochs=20, batch_size=16, verbose=1)

# 5. Make predictions
pred = model.predict(X)

# 6. Plot the results
plt.figure(figsize=(10,5))
plt.plot(scaler.inverse_transform(Y), label='True')
plt.plot(scaler.inverse_transform(pred), label='Predicted')
plt.legend()
plt.title("LSTM Time Series Prediction")
plt.show()
