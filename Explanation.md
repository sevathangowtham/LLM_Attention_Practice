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
