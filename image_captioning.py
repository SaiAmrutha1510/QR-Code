# /path/to/your/project/image_captioning.py
import os
import string
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tqdm import tqdm

# --- 1. DATA PREPARATION ---

def load_captions(filename):
    """Loads and parses the captions file."""
    with open(filename, 'r') as f:
        text = f.read()
    
    mapping = {}
    for line in tqdm(text.split('\n'), desc="Loading Captions"):
        if len(line) < 2:
            continue
        parts = line.split()
        image_id, image_caption = parts[0], parts[1:]
        image_id = image_id.split('.')[0]
        image_caption = ' '.join(image_caption)
        
        if image_id not in mapping:
            mapping[image_id] = []
        mapping[image_id].append(image_caption)
        
    return mapping

def clean_captions(mapping):
    """Cleans captions by removing punctuation, converting to lowercase, etc."""
    table = str.maketrans('', '', string.punctuation)
    for key, captions in tqdm(mapping.items(), desc="Cleaning Captions"):
        for i in range(len(captions)):
            caption = captions[i]
            caption = caption.lower()
            caption = caption.translate(table)
            caption = ' '.join([word for word in caption.split() if len(word) > 1])
            # Add start and end sequence tokens
            captions[i] = 'startseq ' + caption + ' endseq'

def to_vocabulary(captions):
    """Creates a vocabulary from all unique words in the captions."""
    all_captions = set()
    for key in captions.keys():
        [all_captions.update(d.split()) for d in captions[key]]
    return all_captions

# --- 2. IMAGE FEATURE EXTRACTION ---

def extract_image_features(directory):
    """Uses InceptionV3 to extract features from all images."""
    # Load the InceptionV3 model pre-trained on ImageNet
    model = InceptionV3(weights='imagenet')
    # The feature extraction layer is the last layer before the final classification layer
    model = Model(inputs=model.inputs, outputs=model.layers[-2].output)
    print(model.summary())
    
    features = {}
    for name in tqdm(os.listdir(directory), desc="Extracting Image Features"):
        filename = os.path.join(directory, name)
        image = load_img(filename, target_size=(299, 299))
        image = img_to_array(image)
        image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
        image = preprocess_input(image)
        
        feature = model.predict(image, verbose=0)
        image_id = name.split('.')[0]
        features[image_id] = feature
        
    return features

# --- 3. DATA GENERATOR ---

def create_tokenizer(captions):
    """Creates a Keras Tokenizer to map words to integers."""
    all_captions_list = [caption for key in captions for caption in captions[key]]
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_captions_list)
    return tokenizer

def max_caption_length(captions):
    """Finds the length of the longest caption."""
    all_captions_list = [caption for key in captions for caption in captions[key]]
    return max(len(d.split()) for d in all_captions_list)

def data_generator(captions, features, tokenizer, max_length, vocab_size, batch_size):
    """Creates a data generator to feed data to the model in batches."""
    while True:
        image_ids = list(captions.keys())
        np.random.shuffle(image_ids)
        
        for i in range(0, len(image_ids), batch_size):
            batch_image_ids = image_ids[i:i+batch_size]
            
            X1, X2, y = [], [], []
            for image_id in batch_image_ids:
                # Retrieve photo feature
                photo = features[image_id][0]
                
                # For each caption for this image
                for caption in captions[image_id]:
                    # Convert caption to a sequence of integers
                    seq = tokenizer.texts_to_sequences([caption])[0]
                    
                    # Create input-output pairs
                    for j in range(1, len(seq)):
                        in_seq, out_seq = seq[:j], seq[j]
                        in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                        out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                        
                        X1.append(photo)
                        X2.append(in_seq)
                        y.append(out_seq)
            
            yield ([np.array(X1), np.array(X2)], np.array(y))

# --- 4. MODEL DEFINITION ---

def define_model(vocab_size, max_length):
    """Defines the image captioning model."""
    # Image feature extractor model
    inputs1 = Input(shape=(2048,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    # Sequence model
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    # Decoder model
    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)
    
    # Tie it all together [image, seq] [word]
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    
    print(model.summary())
    return model

# --- 5. TRAINING AND INFERENCE ---

def word_for_id(integer, tokenizer):
    """Maps an integer back to a word."""
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

def generate_caption(model, tokenizer, photo_feature, max_length):
    """Generates a caption for an image."""
    in_text = 'startseq'
    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        
        yhat = model.predict([photo_feature, sequence], verbose=0)
        yhat = np.argmax(yhat)
        
        word = word_for_id(yhat, tokenizer)
        if word is None:
            break
        
        in_text += ' ' + word
        if word == 'endseq':
            break
            
    return in_text

# --- MAIN EXECUTION ---

if __name__ == '__main__':
    # --- Configuration ---
    IMAGE_DIR = 'Flickr8k_Dataset'
    CAPTIONS_FILE = 'Flickr8k.token.txt'
    FEATURES_FILE = 'features.npy'
    
    # --- 1. Load and Prepare Data ---
    captions = load_captions(CAPTIONS_FILE)
    clean_captions(captions)
    vocabulary = to_vocabulary(captions)
    print(f'Vocabulary Size: {len(vocabulary)}')
    
    # --- 2. Extract or Load Image Features ---
    if not os.path.exists(FEATURES_FILE):
        image_features = extract_image_features(IMAGE_DIR)
        np.save(FEATURES_FILE, image_features)
    else:
        print(f"Loading pre-extracted features from {FEATURES_FILE}...")
        image_features = np.load(FEATURES_FILE, allow_pickle=True).item()

    # For simplicity, we'll train on a subset of the data.
    # For a real model, use a proper train/test split.
    train_image_ids = list(image_features.keys())[:6000]
    train_captions = {k: captions[k] for k in train_image_ids}
    
    # --- 3. Tokenize Text ---
    tokenizer = create_tokenizer(train_captions)
    vocab_size = len(tokenizer.word_index) + 1
    max_length = max_caption_length(train_captions)
    print(f'Vocabulary Size: {vocab_size}')
    print(f'Max Caption Length: {max_length}')
    
    # --- 4. Define and Train Model ---
    model = define_model(vocab_size, max_length)
    
    # Training parameters
    epochs = 10 # Increase for better results
    batch_size = 64
    steps = len(train_captions) // batch_size
    
    # Create the data generator
    generator = data_generator(train_captions, image_features, tokenizer, max_length, vocab_size, batch_size)
    
    # Fit the model
    print("\n--- Starting Training ---")
    model.fit(generator, epochs=epochs, steps_per_epoch=steps, verbose=1)
    
    # Save the model
    model.save('captioning_model.h5')
    print("Training complete. Model saved to captioning_model.h5")

    # --- 5. Evaluate the Model (Example) ---
    print("\n--- Generating Example Caption ---")
    # Use an image from the "test" set (images not in the first 6000)
    test_image_id = list(image_features.keys())[7000]
    test_image_path = os.path.join(IMAGE_DIR, test_image_id + '.jpg')
    
    photo_feature = image_features[test_image_id]
    
    # Generate caption
    generated_caption = generate_caption(model, tokenizer, photo_feature, max_length)
    
    # Display results
    print(f"\nImage: {test_image_path}")
    image = Image.open(test_image_path)
    # image.show() # Uncomment to display the image
    
    print("Original Captions:")
    for caption in captions[test_image_id]:
        print(f" - {caption}")
        
    print("\nGenerated Caption:")
    # Remove start/end tokens for display
    final_caption = generated_caption.replace('startseq', '').replace('endseq', '').strip()
    print(f" > {final_caption}")

