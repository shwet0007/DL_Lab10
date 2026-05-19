# DL Lab 10 - LSTM Weather Prediction

This project uses an LSTM neural network to predict Delhi temperature values from historical daily climate data.

The notebook file is `DL_Lab10.ipynb`, and the dataset file is `DailyDelhiClimateTrain.csv`.

## Google Drive Folder

- [DL Lab 10 Google Drive Folder](https://drive.google.com/drive/folders/1tq9TehV3p8IGtAUU-DI1CQSSOO3FO_5r)

## What This Project Does

The code follows these main steps:

1. Install and import the required Python libraries.
2. Load the Delhi climate dataset.
3. Keep only the date and mean temperature columns.
4. Plot the historical temperature data.
5. Scale temperature values between 0 and 1.
6. Convert the data into 30-day input sequences.
7. Split the data into training and testing sets.
8. Build and train an LSTM model.
9. Compare actual and predicted temperatures.
10. Predict the temperature for the next 7 days.

## How To Run

Open `DL_Lab10.ipynb` in Jupyter Notebook, JupyterLab, VS Code, or Google Colab.

Run each cell from top to bottom.

If the libraries are not installed, run the first cell:

```python
pip install numpy pandas matplotlib scikit-learn tensorflow
```

## Dataset

The dataset is `DailyDelhiClimateTrain.csv`.

It contains daily weather data with columns such as:

- `date`: The date of the weather record.
- `meantemp`: The average temperature for that day.
- `humidity`: Humidity value.
- `wind_speed`: Wind speed value.
- `meanpressure`: Mean pressure value.

In this notebook, only `date` and `meantemp` are used.

## Line By Line Code Explanation

### Cell 1: Install Required Libraries

| Code | Explanation |
| --- | --- |
| `pip install numpy pandas matplotlib scikit-learn tensorflow` | Installs all the libraries needed for this project. `numpy` handles arrays, `pandas` handles data tables, `matplotlib` creates graphs, `scikit-learn` provides data scaling, and `tensorflow` is used to build the LSTM model. |

### Cell 2: Import Libraries

| Code | Explanation |
| --- | --- |
| `import numpy as np` | Imports NumPy and gives it the short name `np`. NumPy is used for numerical operations and array handling. |
| `import pandas as pd` | Imports Pandas and gives it the short name `pd`. Pandas is used to read and work with CSV data. |
| `import matplotlib.pyplot as plt` | Imports Matplotlib's plotting module and gives it the short name `plt`. This is used to draw graphs. |
| `from sklearn.preprocessing import MinMaxScaler` | Imports `MinMaxScaler`, which is used to convert temperature values into a smaller range, usually between 0 and 1. |
| `from tensorflow.keras.models import Sequential` | Imports the `Sequential` model type. This lets us build a neural network layer by layer. |
| `from tensorflow.keras.layers import LSTM, Dense` | Imports the `LSTM` layer for time series learning and the `Dense` layer for the final prediction output. |

### Cell 3: Load The Dataset

| Code | Explanation |
| --- | --- |
| `df = pd.read_csv("DailyDelhiClimateTrain.csv")` | Reads the CSV file and stores it in a Pandas DataFrame named `df`. A DataFrame is like a table with rows and columns. |
| `print(df.head())` | Prints the first 5 rows of the dataset so we can quickly check if the file loaded correctly. |

### Cell 4: Prepare The Data

| Code | Explanation |
| --- | --- |
| `# Select only required columns` | This comment explains that the next line keeps only the useful columns for this project. |
| `df = df[['date', 'meantemp']]` | Keeps only the `date` and `meantemp` columns. Other columns are removed because this model predicts temperature using past temperature values only. |
| `# Rename columns` | This comment explains that the next line gives simpler names to the columns. |
| `df.columns = ['Date', 'Temperature']` | Renames `date` to `Date` and `meantemp` to `Temperature`, making the data easier to read. |
| `# Convert date column` | This comment explains that the next line changes the date column into a proper date format. |
| `df['Date'] = pd.to_datetime(df['Date'])` | Converts the `Date` column from text into real date values that Pandas can understand. |
| `df.set_index('Date', inplace=True)` | Makes the `Date` column the index of the DataFrame. This is useful because the data is time based. |
| `print(df.head())` | Prints the first 5 rows again to confirm that the data now has `Date` as the index and `Temperature` as the main column. |

### Cell 5: Plot Historical Temperature

| Code | Explanation |
| --- | --- |
| `plt.figure(figsize=(10,5))` | Creates a new graph with width 10 and height 5. |
| `plt.plot(df['Temperature'], label='Temperature')` | Draws a line graph of the temperature values. The label is used in the legend. |
| `plt.title("Delhi Temperature Over Time")` | Adds a title to the graph. |
| `plt.xlabel("Date")` | Adds the label `Date` to the x-axis. |
| `plt.ylabel("Temperature")` | Adds the label `Temperature` to the y-axis. |
| `plt.legend()` | Shows the legend on the graph. |
| `plt.show()` | Displays the graph. |

### Cell 6: Scale The Data

| Code | Explanation |
| --- | --- |
| `scaler = MinMaxScaler()` | Creates a scaler object. It will convert the temperature values into a smaller range. |
| `scaled_data = scaler.fit_transform(df[['Temperature']])` | Learns the minimum and maximum temperature values, then scales all temperature values between 0 and 1. This helps the LSTM model train better. |

### Cell 7: Create Input And Output Sequences

| Code | Explanation |
| --- | --- |
| `def create_dataset(data, time_step=30):` | Defines a function named `create_dataset`. It creates input and output data for the LSTM. `time_step=30` means the model will look at 30 days of data to predict the next day. |
| `X, y = [], []` | Creates two empty lists. `X` will store the input sequences, and `y` will store the correct answer for each sequence. |
| `for i in range(len(data) - time_step):` | Loops through the data. It stops early so there are always 30 days available for input and 1 next day available for output. |
| `X.append(data[i:i+time_step])` | Adds 30 continuous days of scaled temperature data into `X`. This becomes one input example. |
| `y.append(data[i+time_step])` | Adds the temperature value immediately after those 30 days into `y`. This is the value the model should learn to predict. |
| `return np.array(X), np.array(y)` | Converts `X` and `y` from Python lists into NumPy arrays and returns them. Neural networks work better with arrays. |
| `time_step = 30` | Stores the number of previous days the model will use for prediction. Here, it uses 30 days. |
| `X, y = create_dataset(scaled_data, time_step)` | Calls the function and creates the final input data `X` and output data `y`. |
| `print(X.shape, y.shape)` | Prints the shapes of `X` and `y`. This helps confirm that the data is in the correct format. |

### Cell 8: Split Data Into Training And Testing Sets

| Code | Explanation |
| --- | --- |
| `train_size = int(len(X) * 0.8)` | Calculates 80 percent of the total data size. This will be used for training. |
| `X_train, X_test = X[:train_size], X[train_size:]` | Splits the input data into training data and testing data. The first 80 percent is for training, and the remaining 20 percent is for testing. |
| `y_train, y_test = y[:train_size], y[train_size:]` | Splits the output values in the same way as the input data. |

### Cell 9: Build The LSTM Model

| Code | Explanation |
| --- | --- |
| `model = Sequential()` | Creates an empty sequential model. Layers will be added one after another. |
| `model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1)))` | Adds the first LSTM layer with 50 units. `return_sequences=True` means this layer sends a sequence to the next LSTM layer. `input_shape=(time_step, 1)` means each input has 30 time steps and 1 feature, which is temperature. |
| `model.add(LSTM(50))` | Adds a second LSTM layer with 50 units. This layer summarizes the learned time pattern into one output. |
| `model.add(Dense(1))` | Adds the final output layer. It has 1 neuron because the model predicts one temperature value. |
| `model.compile(optimizer='adam', loss='mean_squared_error')` | Prepares the model for training. `adam` helps update the model weights, and `mean_squared_error` measures how far predictions are from actual values. |
| `model.summary()` | Prints the model structure, including layers and number of trainable parameters. |

### Cell 10: Train The Model

| Code | Explanation |
| --- | --- |
| `history = model.fit(` | Starts training the model and saves the training details in `history`. |
| `X_train, y_train,` | Provides the training input data and correct output values. |
| `epochs=20,` | Trains the model for 20 full passes over the training data. |
| `batch_size=32,` | Uses 32 samples at a time while training. This makes training more efficient. |
| `validation_data=(X_test, y_test)` | Checks the model on test data after each epoch so we can see how well it performs on unseen data. |
| `)` | Ends the `model.fit()` function call. |

### Cell 11: Plot Training And Validation Loss

| Code | Explanation |
| --- | --- |
| `plt.plot(history.history['loss'], label='Training Loss')` | Plots the training loss for each epoch. Training loss shows how well the model learned from the training data. |
| `plt.plot(history.history['val_loss'], label='Validation Loss')` | Plots the validation loss for each epoch. Validation loss shows how well the model performs on test data. |
| `plt.title("Model Loss")` | Adds a title to the graph. |
| `plt.xlabel("Epochs")` | Labels the x-axis as epochs. |
| `plt.ylabel("Loss")` | Labels the y-axis as loss. Lower loss usually means better predictions. |
| `plt.legend()` | Shows the graph legend. |
| `plt.show()` | Displays the loss graph. |

### Cell 12: Make Predictions And Convert Back To Real Temperatures

| Code | Explanation |
| --- | --- |
| `train_predict = model.predict(X_train)` | Uses the trained model to predict temperatures for the training data. |
| `test_predict = model.predict(X_test)` | Uses the trained model to predict temperatures for the testing data. |
| `# Convert back to original values` | This comment explains that the next lines undo the scaling. |
| `train_predict = scaler.inverse_transform(train_predict)` | Converts scaled training predictions back into real temperature values. |
| `test_predict = scaler.inverse_transform(test_predict)` | Converts scaled testing predictions back into real temperature values. |
| `y_train_actual = scaler.inverse_transform(y_train)` | Converts the actual training values back into real temperature values. |
| `y_test_actual = scaler.inverse_transform(y_test)` | Converts the actual testing values back into real temperature values. |

### Cell 13: Plot Actual And Predicted Values

| Code | Explanation |
| --- | --- |
| `plt.figure(figsize=(12,6))` | Creates a new graph with width 12 and height 6. |
| `# Plot actual data` | This comment explains that the next line draws the real temperature data. |
| `plt.plot(df.index, df['Temperature'], label='Actual', linewidth=2)` | Plots the actual historical temperature values using the dates from the DataFrame index. |
| `# Train prediction index` | This comment explains that the next line creates dates for training predictions. |
| `train_dates = df.index[time_step: time_step + len(train_predict)]` | Selects the dates that match the training predictions. The first prediction starts after the first 30 days. |
| `# Test prediction index` | This comment explains that the next line creates dates for testing predictions. |
| `test_dates = df.index[time_step + len(train_predict): time_step + len(train_predict) + len(test_predict)]` | Selects the dates that match the testing predictions. These dates come after the training prediction dates. |
| `# Plot predictions` | This comment explains that the next lines draw the predicted values. |
| `plt.plot(train_dates, train_predict, label='Train Prediction')` | Plots the model predictions for the training period. |
| `plt.plot(test_dates, test_predict, label='Test Prediction')` | Plots the model predictions for the testing period. |
| `plt.title("LSTM Temperature Prediction (Delhi)")` | Adds a title to the graph. |
| `plt.xlabel("Date")` | Labels the x-axis as date. |
| `plt.ylabel("Temperature")` | Labels the y-axis as temperature. |
| `plt.legend()` | Shows the graph legend. |
| `plt.grid()` | Adds grid lines to make the graph easier to read. |
| `plt.show()` | Displays the final prediction graph. |

### Cell 14: Predict The Next 7 Days

| Code | Explanation |
| --- | --- |
| `future_steps = 7` | Sets the number of future days to predict. Here, the model predicts 7 days. |
| `last_data = scaled_data[-time_step:]` | Takes the last 30 days of scaled temperature data. These values are used as the starting input for future prediction. |
| `future_predictions = []` | Creates an empty list to store future predicted temperatures. |
| `for _ in range(future_steps):` | Runs a loop 7 times, once for each future day. The `_` is used because the loop number itself is not needed. |
| `pred = model.predict(last_data.reshape(1, time_step, 1))` | Reshapes the last 30 days into the format expected by the LSTM and predicts the next day's temperature. |
| `future_predictions.append(pred[0][0])` | Takes the predicted number and stores it in the `future_predictions` list. |
| `last_data = np.append(last_data[1:], pred, axis=0)` | Removes the oldest day from `last_data` and adds the new predicted day. This updated 30-day window is used for the next prediction. |
| `# Convert back to original scale` | This comment explains that the next lines undo the scaling. |
| `future_predictions = scaler.inverse_transform(` | Starts converting future predictions from scaled values back to real temperature values. |
| `np.array(future_predictions).reshape(-1,1)` | Converts the future predictions list into a 2D NumPy array, which is the format required by `inverse_transform`. |
| `)` | Ends the `inverse_transform` function call. |
| `print("Next 7 Days Temperature Prediction:")` | Prints a heading before showing the predicted values. |
| `print(future_predictions)` | Prints the next 7 predicted temperature values. |

### Cell 15: Plot Future Predictions

| Code | Explanation |
| --- | --- |
| `future_dates = pd.date_range(` | Starts creating future dates using Pandas. |
| `start=df.index[-1],` | Starts from the last date available in the dataset. |
| `periods=future_steps+1,` | Creates one extra date because the first date is the last existing date, not a future date. |
| `freq='D'` | Uses daily frequency, meaning each date is one day after the previous date. |
| `)[1:]` | Removes the first date so only future dates remain. |
| `plt.figure(figsize=(10,5))` | Creates a new graph with width 10 and height 5. |
| `plt.plot(df.index, df['Temperature'], label='Historical')` | Plots all historical temperature values. |
| `plt.plot(future_dates, future_predictions, label='Future Forecast', marker='o')` | Plots the 7 future predicted temperatures and marks each point with a circle. |
| `plt.title("Future Temperature Prediction (Delhi)")` | Adds a title to the graph. |
| `plt.legend()` | Shows the graph legend. |
| `plt.show()` | Displays the graph. |

## Important Beginner Notes

- LSTM stands for Long Short-Term Memory. It is a type of neural network that works well with sequence data, such as time series.
- A time series is data collected in order over time, such as daily temperature.
- Scaling is important because neural networks usually train better when input values are small and consistent.
- The model uses the previous 30 days of temperature to predict the next day's temperature.
- The 7-day forecast is made step by step. After predicting one day, that prediction is reused to help predict the next day.
