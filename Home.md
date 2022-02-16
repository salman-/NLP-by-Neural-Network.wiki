# Welcome to the NLP-by-Neural-Network wiki!

We can create the NLP Neural-Network with different layers such as `GRU`, `LSTM`, `Bidirectional`, `Conv1D` but they all have similar architecture. 
In all the networks, the order of layers are the same:

1. Get the Input text using an `tensorflow.keras.layers.Input`
2. Preprocessing the input text using the `tensorflow.keras.layers.TextVectorization`
3. Embedding the obtained tokens using `tensorflow.keras.layers.Embedding` 
4. Get the output using a `tensorflow.keras.layers.Dense(1,activation='relu')`

## Simple NLP NN
WE should use the `GlobalAveragePooling1D()(x)` to convert the 2 dimensional output of the Embedding layer to 1 dimensional vector and then pass it to the output layer.

<pre>
input = Input(shape=(1,),dtype='string')
x = text_vectorization_layer(input)
x = Embedding(input_dim=len(ngram_tokens),embeddings_initializer='uniform',output_dim=128, name= 'embeding_layer')(x)
x = GlobalAveragePooling1D()(x)
output = Dense(1,activation='sigmoid')(x)

model = tf.keras.Model(input,output)

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'] )

model.fit(x=train_sentences,y=train_labels,epochs=6,validation_data=(val_sentences,val_labels))
</pre>

## NLP using LSTM layer

<pre>
input = Input(shape=(1,),dtype='string')
x = text_vectorization_layer(input)
x = embeding(x)
x = LSTM(64)(x)
output = Dense(1,activation='sigmoid')(x)

model = tf.keras.Model(input,output)

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'] )

model.fit(x=train_sentences,y=train_labels,epochs=6,validation_data=(val_sentences,val_labels))
</pre>

## NLP using GRU layer

<pre>
input = Input(shape=(1,),dtype='string')
x = text_vectorization_layer(input)
x = embeding(x)
x = GRU(64)(x)
output = Dense(1,activation='sigmoid')(x)

model = tf.keras.Model(input,output)

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'] )

model.fit(x=train_sentences,y=train_labels,epochs=6,validation_data=(val_sentences,val_labels))
</pre>

## NLP Bidirectional

Bidirectional is a rapper for any other layer. So, we can rap the GRU or LSTM layers inside a bidirectional layer.

<pre>
input = Input(shape=(1,),dtype='string')
x = text_vectorization_layer(input)
x = embeding(x)
x = Bidirectional(LSTM(64))(x)
output = Dense(1,activation='sigmoid')(x)

model = tf.keras.Model(input,output)

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'] )

model.fit(x=train_sentences,y=train_labels,epochs=6,validation_data=(val_sentences,val_labels))
</pre>

## NLP using Conv1D

<pre>
input = Input(shape=(1,),dtype='string')
x = text_vectorization_layer(input)
x = embeding(x)
x = Conv1D(filters=32, kernel_size=3 ,activation='relu')(x)
x = GlobalMaxPool1D()(x)
output = Dense(1,activation='sigmoid')(x)

model = tf.keras.Model(input,output)

model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'] )

model.fit(x=train_sentences,y=train_labels,epochs=6,validation_data=(val_sentences,val_labels))
</pre>