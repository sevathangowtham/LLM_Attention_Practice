attention workflow and what job can be done as attention , how will it help and what is is?

## step 1 workflow of attention.
```     
        1 input cards X                  <- this file now
        2 make Query, Key, Value
        3 score every pair
        4 scale and mask
        5 softmax -> shares
        6 mix the Values
        7 join the heads, x Wo
         ```

```  
the aboue one is all about the way to do the work. in the backend.
## what is attention?
the self aatention is a bring the mening of the word with help of surrounding word.
with help of surrounding word. an LLM understand the meaning of the context. like how our brine understand the the sentence the same way it do too. 

```The Attention Mechanism helps the model focus on the relevant words to interpret the intended meaning.```
+
## One head attention. 
simple wahy to understand is : let's think of onw bnine can do like 
```
Q = x · Wq     (the question version)
K = x · Wk     (the label version)
V = x · Wv     (the content version)
```
```Query :```  WHAT I'M LOOKIG FOR  , 
```Key :``` WHAT AM I HOLDING OR THE LABLE
```Value :``` THEFINAL

the whole idea is how Attention is carring the the ening of one word and how internally working too

input is ``` the river bank``` 

## output 
``` 
sentence A: ['river', 'bank'] -> card of 'bank' = [0.6, 0.4]
sentence B: ['money', 'bank'] -> card of 'bank' = [0.6, 0.4]
same card in both sentences? True
shape in : (3, 8)
shape out: (3, 8)    (must be the same)

shares of head 0 (row = the word that looks, column = the word it looks at):
    [1.0, 0.0, 0.0]
    [0.466, 0.534, 0.0]
    [0.361, 0.317, 0.322]

CHECKS
  shape out equals shape in            : PASS
  every row of shares adds up to 1     : PASS
  future words get a share of 0 (mask) : PASS
  first word can only look at itself   : PASS

simple attention is a special case (identity weights, no mask, no scaling):
  shares for bank: [0.47, 0.53]  new card of bank: [0.318, 0.682]
  (same as attention_simple.py: [0.47, 0.53] and [0.318, 0.682])

  ```