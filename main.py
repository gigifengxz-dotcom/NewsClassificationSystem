import tkinter as tk
import tensorflow as tf
from tkinter import messagebox, Label
from loadDatasetForToken import convert_token, get_token
import numpy as np

config = tf.compat.v1.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)


def text_cnn_predict():
    tokenizer, texts, labels, labels_index = get_token()
    labels_dict = {value: key for key, value in labels.items()}
    result = textExample.get("1.0", "end")
    news = [result]
    print(news)
    process_news = convert_token(news, tokenizer)
    print(process_news)

    text_cnn_model = tf.keras.models.load_model("./pretrainModels/textCNN.h5")

    predicted = text_cnn_model.predict(process_news)
    new_label_index = np.argmax(predicted, axis=1)

    label = labels_dict[new_label_index[0]]
    print(label)
    messagebox.showinfo("Predict", "The news topic is " + str(label))


def bert_predict():
    pass


# codes of GUI
window = tk.Tk()
window.title('News Classification System')
window.geometry("565x240")
textExample = tk.Text(window, height=10)
textExample.grid(row=0, columnspan=2)
hint = Label(window, text="Please wait a few moment for prediction.")
hint.grid(row=1, columnspan=2)
text_cnn_Button = tk.Button(window, height=1, width=10, text="TextCNN", command=text_cnn_predict)
bert_Button = tk.Button(window, height=1, width=10, text="BERT", command=bert_predict)
text_cnn_Button.grid(row=2, column=0)
bert_Button.grid(row=2, column=1)
window.mainloop()
