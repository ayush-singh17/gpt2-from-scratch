# # import re
# # with open("tokenizing_text/the-verdict.txt","r",encoding="utf-8") as f:
# #     raw_text = f.read()
# # print("Total number of Character: ",len(raw_text))
# # print(raw_text[:99])

# # # import re
# # # text = "Hello, world. Is this-- a test?"
# # # result = re.split(r'([,.:;?_!"()\']|--|\s)',text)
# # # result = [item for item in result if item.strip()]
# # # print(result)

# # ##this is about breaking the words into tokens
# # preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)',raw_text)
# # preprocessed = [item.strip() for item in preprocessed if item.strip()]
# # print(len(preprocessed))
# # print(preprocessed[:30])

# # ##now we create the token ids(tokens->integers)
# # all_words = sorted(set(preprocessed))
# # vocab_size = len(all_words)
# # print(vocab_size)

# # vocab = {token:integer for integer,token in enumerate(all_words)}
# # for i,item in enumerate(vocab.items()):
# #     print(item)
# #     if i>=50:
# #         break

# # #Adding unk and endoftext to help the tokenizer handle unknown words and tellning the llm about the independent text(unrelated text)

# # all_tokens = sorted(list(set(preprocessed)))
# # all_tokens.extend(["<|endoftext|>","<|unk|>"])
# # vocab = {token:integer for integer,token in enumerate(all_tokens)}
# # print(len(vocab.items()))
# # for i,item in enumerate(list(vocab.items())[-5:]):
# #     print(item)

# # class SimpleTokenizerV1:
# #     def __init__(self,vocab):
# #         self.str_to_int = vocab #Stores Vocabulary
# #         self.int_to_str = {i:s for s,i in vocab.items()} #creates inverse vocabulary

# #     def encode(self,text): #processes input text into token-ids
# #         preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)',text)
# #         preprocessed = [
# #             item.strip() for item in preprocessed if item.strip()
# #         ]
# #         ids = [self.str_to_int[s] for s in preprocessed]
# #         return ids

# #     def decode(self,ids): #convert token-ids back into text
# #         text = " ".join([self.int_to_str[i] for i in ids])

# #         text = re.sub(r'\s+([,.?!"()\'])',r'\1',text) #removes spaces before the specified punctuation
# #         return text


# # class SimpleTokenizerV2:
# #     def __init__(self,vocab):
# #         self.str_to_int = vocab #Stores Vocabulary
# #         self.int_to_str = {i:s for s,i in vocab.items()} #creates inverse vocabulary

# #     def encode(self,text): #processes input text into token-ids
# #         preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)',text)
# #         preprocessed = [
# #             item.strip() for item in preprocessed if item.strip()
# #         ]
# #         preprocessed = [item if item in self.str_to_int
# #                         else "<|unk|>" for item in preprocessed] #replaces unknown words by <|unk|> tokens
# #         ids = [self.str_to_int[s] for s in preprocessed]
# #         return ids

# #     def decode(self,ids): #convert token-ids back into text
# #         text = " ".join([self.int_to_str[i] for i in ids])

# #         text = re.sub(r'\s+([,.:;?!"()\'])',r'\1',text) #removes spaces before the specified punctuation
# #         return text

# # # tokenizer = SimpleTokenizerV1(vocab)
# # # # text = """"It's the last he painted, you know,"
# # # #         Mrs. Gisburn said with pardonable pride."""
# # # # ids = tokenizer.encode(text)
# # # text = "Hello, do you like tea?" # this gives error because 'Hello' is not in our short story the verdict
# # # ids = tokenizer.encode(text)
# # # print(ids)
# # # print(tokenizer.decode(ids))

# # #handles unknown dictionary words

# # # tokenizer = SimpleTokenizerV2(vocab)
# # # text1 = "Hello, do you like tea?"
# # # text2 = "In the sunlit terraces of the palace."
# # # text = " <|endoftext|> ".join((text1,text2))
# # # print(text)
# # # ids = tokenizer.encode(text)
# # # print(ids)
# # # print(tokenizer.decode(ids))


# # #we are using tiktoken for bpe(byte pair encoding)


# # #bpe can handle any words, if the word exist in the vocabulary then all good but if the word does not exist it either breaks the word into subwords or individual characters(so in this sence it can parse any word and it does not need <|unk|> token(special tokens))
# import tiktoken
# tokenizer = tiktoken.get_encoding("gpt2")

# # text = (
# #     # "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
# #     # "of someunknownPlace."
# #     "Akwirw ier"
# # )
# # #encoding(token->integer)
# # integers = tokenizer.encode(text,allowed_special={"<|endoftext|>"})
# # print(integers)

# # #decoding(integer->string)
# # strings = tokenizer.decode(integers)
# # print(strings)

# #implementing the data loader that fetches the input-target pair
# with open("tokenizing_text/the-verdict.txt","r",encoding="utf-8") as f:
#     raw_text = f.read()

# enc_text = tokenizer.encode(raw_text)
# print(len(enc_text))

# enc_sample = enc_text[50:]
# context_size = 4 #determines how many tokens are included in the input
# #inptu-target pair
# # x = enc_sample[:context_size] #input
# # y = enc_sample[1:context_size+1] #target
# # print(f"x: {x}")
# # print(f"y:      {y}")
# for i in range(1,context_size+1):
#     context = enc_sample[:i]
#     desired = enc_sample[i]
#     print(tokenizer.decode(context),"---->",tokenizer.decode([desired]))


#implementing data loader that will create input-target pair as PyTorch tensors(this is a multidimensional array)

import torch
import tiktoken
from torch.utils.data import Dataset,DataLoader

class GPTDatasetV1(Dataset):
    def __init__(self,txt,tokenizer,max_length,stride): #this tells how the data should be loaded
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt) #tokenizes the text
        for i in range(0,len(token_ids)-max_length,stride): #using sliding window to chunk the book into overlapping sequences of max_length
            input_chunk = token_ids[i:i+max_length]
            target_chunk = token_ids[i+1:i+max_length+1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self): #returns the total number of rows
        return len(self.input_ids)
    def __getitem__(self, idx): #returns the single row from the dataset at index 'idx'
        return self.input_ids[idx],self.target_ids[idx]


def create_dataloader_v1(txt,batch_size=4,max_length=256,stride=128,shuffle=True,drop_last=True,num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2") #initialises the tokenizer
    dataset = GPTDatasetV1(txt,tokenizer,max_length,stride) #creates dataset
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last, #drops the last batch if it is shorter than the batch size to prevent loss spikes during training
        num_workers=num_workers #number of cpu processes to use for preprocessing
    )
    return dataloader

with open("tokenizing_text/the-verdict.txt","r",encoding="utf-8") as f:
    raw_text = f.read()

dataloader = create_dataloader_v1(raw_text,batch_size=8,max_length=4,stride=4,shuffle=False)
data_iter = iter(dataloader)
first_batch = next(data_iter)
print(first_batch)
second_batch = next(data_iter)
print(second_batch)

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(6,3)
print("\n",embedding_layer.weight)

#created embedding weights with dimension of 256
vocab_size = 50257
output_dim = 256
token_embedding_layer = torch.nn.Embedding(vocab_size,output_dim)
#created input-target pair in tensor
max_length = 4
dataloader = create_dataloader_v1(
    raw_text,batch_size=8,max_length=max_length,stride=max_length,shuffle=False
)
data_iter = iter(dataloader)
inputs,targets = next(data_iter)
print(inputs)
print("\n\n",inputs.shape)

token_embedding = token_embedding_layer(inputs)
print(token_embedding.shape)

#absolute position embedding
context_length = max_length
pos_embedding_layer = torch.nn.Embedding(context_length,output_dim)
pos_embedding = pos_embedding_layer(torch.arange(context_length))
print(pos_embedding.shape)

#adding the position embedding to the token embedding
input_embedding = token_embedding + pos_embedding #this is the final embeddings which we will give to the llm to train
print(input_embedding.shape)