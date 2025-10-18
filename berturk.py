import numpy as np 
import pandas as pd 
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.wordnet import WordNetLemmatizer #wordnet : veri tabani lemmatization 
import emoji
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

df = pd.read_csv("e-ticaret_urun_yorumlari.csv", sep=";", encoding="utf-8-sig")
df.head()
df.info()

print("NaN : " ,df.isnull().sum()) #NaN degerleri icin

print("Yinelenen :" , df.duplicated().sum()) #yinelenen satir icin
df = df.drop_duplicates()


sayi = df.Durum.nunique() #kac farkli deger var
#print(sayi)

def label_encode(x):
    if x == 0 :
        return 0
    if x == 1:
        return 1
    if x == 2 :
        return 2
    
def label2name(x):
    if x == 0:
        return "Negative"
    if x == 1:
        return "Positive"
    if x == 2:
        return "Neutral"
#print(df.Durum.values)

df["label"] = df["Durum"].apply(lambda x: label_encode(x))
df["label_name"] = df["label"].apply(lambda x: label2name(x))
df.head()


def clean_text(text):
    text=text.lower() # kucuk harf
    #text=re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text=emoji.demojize(text)
    stop_words=set(stopwords.words("turkish"))
    
    text = text.split() #kelimeleri bolme
    text=(word for word in text if word not in stop_words)
    
    lemmatizer = WordNetLemmatizer() # govde bulma 
    lemmatized_words=[lemmatizer.lemmatize(word) for word in text]
    
    clean_words=" ".join(lemmatized_words)
    
    
    return clean_words
df["lemmatize_text"]=df.Metin.apply(lambda x: clean_text(x))
df["text_lenght"]=df["Metin"].agg(len)
#*******************

from collections import Counter
most_word=" ".join(df["Metin"].values).split()
word_counts=Counter(most_word)
word_counts.most_common()
most_common_words_list = [{'word': word, 'count': count} for word, count in word_counts.items()]

#kelimelerin adetleri
most_words_df=pd.DataFrame(data=most_common_words_list,columns=["word","count"])
most_words_df.head()
#*******************
#gorsellestirme
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(15,15))
plt.subplot(2,1,1)
sns.barplot(data=most_words_df[:20].sort_values(by="count",ascending=False) ,y="word",x="count",palette="viridis")


labels=most_words_df[:8].sort_values(by="count",ascending=False)["word"].values
sizes=most_words_df[:8].sort_values(by="count",ascending=False)["count"].values
explode = (0.1, 0, 0, 0,0,0,0,0) 
colors = ['gold', 'yellowgreen', 'lightcoral', 'lightskyblue',"Cyan","red","orange","Brown"]

plt.figure(figsize=(15,15))
plt.subplot(2,1,2)

plt.pie(sizes,explode=explode,labels=labels,colors=colors,autopct='%1.1f%%', shadow=True,textprops={'fontsize': 10},labeldistance=0.85, startangle=0)
plt.title("most used words")
plt.gca().add_artist(plt.Circle((0,0),0.70,fc='white'))

plt.gcf().set_facecolor('#f0f0f0')

plt.tight_layout()
plt.show()

#*****************

from wordcloud import WordCloud


text=str(list(df["Metin"]))
plt.rcParams['figure.figsize'] = (15, 15)
wordcloud = WordCloud(background_color = 'white', width = 1200,  height = 1200, max_words = 121).generate(text)
plt.imshow(wordcloud)
plt.axis('off')
plt.show()

#**********************
#model bolme
from sklearn.model_selection import train_test_split

train_text,val_text,train_label,val_label=train_test_split(df['lemmatize_text'], df['label'], test_size=0.15, random_state=42)

train_text,test_text,train_label,test_label=train_test_split(train_text, train_label, test_size=0.1, random_state=42)

print("train_text shape: ",train_text.shape)
print("val_text shape:",val_text.shape)
print("test_text shape: ",test_text.shape)

#*********************
import torch
from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

def bert_tokenize(text):
    tokenized= tokenizer(text.tolist(), padding=True, truncation=True, return_tensors="pt")
    return tokenized

train_tokenized=bert_tokenize(train_text)
val_tokenized=bert_tokenize(val_text)
test_tokenized=bert_tokenize(test_text)

train_label= torch.tensor(train_label.tolist())
val_label= torch.tensor(val_label.tolist())
test_label= torch.tensor(test_label.tolist())

train_dataset= torch.utils.data.TensorDataset(train_tokenized["input_ids"],train_tokenized["attention_mask"],train_label)
val_dataset= torch.utils.data.TensorDataset(val_tokenized["input_ids"],val_tokenized["attention_mask"],val_label)
test_dataset= torch.utils.data.TensorDataset(test_tokenized["input_ids"],test_tokenized["attention_mask"],test_label)

batch_size = 32
train_dataloader= torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataloader= torch.utils.data.DataLoader(test_dataset, batch_size=batch_size)
val_dataloader= torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=True)

