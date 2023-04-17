# PoC on weak supervision for Donut training:
### Author: Damiano Fassina

## Description:

### Phase 1: preparing the dataset

I split the silver table in two tables: human-labelled (HL) and metadata-labelled (ML) data. HL data will be used to train classifiers to help us cleaning the labels, ML data are the data with imprecise labels, that we are aiming to improve.

Initially I randomly selected pages from the metadata labels, but that turned out not to be ideal, because it breaks the documents up, which normally for training would be fine (since our unit is a page), but for label cleaning purposes is better to preserve documents integrity, i.e. not to lose pages on the way. This is because the target is to, when possible, assign a different label to each page, instead of keeping the metadata labels, which assign all the labels to each document page.

After that, I tried to randomly select 1000 single-intent documents and 1000 multi-intent documents, but this also did not work, because the sampled documents have different intent with respect to the intents in the HL documents. Thus, if we train a classifier based on the HL data, we cannot use it on ML data with different intents.

The third, and final, approach, consisted in selecting documents from the ML data that had the same intents with respect to the HL data. 

After analysing the ML data, one important consideration is that the labellers have labelled very few pages with more than one intent. In other words, the vast majority of pages have been labelled with only one intent. Thus, it seems like the multi-label case is unlikely, at least in multi-intent documents with more than one page.

So, starting from the ML data, we selected only the documents that had the same intents as the HL ones have, we then filtered for multi-intent documents only (if single-intent, then ConvNext filtering is enough to improve the labels). It turns out that the only multi-intent documents in the ML data that have intents in common with the ones labelled by the labellers are: ['changeofaddress','mandates'].

So we selected only the documents with ['changeofaddress','mandates'] as intent combination. It is a dataframe with 6705 pages (932 docs). 


### Phase 2: ConvNext inference

On the dataframe sampled above, I performed inference with the ConvNext model that I had previously fine-tuned. Each page in the sampled dataframe is classified as 'intent','useless', or 'global'. This step is to help identify the pages inside a document which do not contain intent information (useless and global).


### Phase 3: BERT training

From the silver table, I now consider only the HL (human labelled) data. And, from those, only the ones labelled with either changeofaddress or mandates. These are 2208 pages. I used these to fine-tune BERT for text classification. I used the words from textract (properly cleaned) to fine-tune BERT to recognise changeofaddress or mandates. The 2208 human labelled pages were split in 1766 train, 221 val and 221 test images (80-10-10% split). Basically a binary text classifier is trained.

|metrics| value |
| :---: | :---: | 
|training pages |1766|
|validation pages |221|
|test pages |221|
|epochs number |10|
|validation accuracy |0.977|
|test accuracy |0.986|


### Phase 4: BERT inference

On the ML (metadata labelled) sampled dataframe, after ConvNext inference, I performed inference also with the BERT model fine-tuned on phase 3. But this is done only on the pages that were classified as "intent" by ConvNext, to avoid doing inference on useless pages. 

Finally, I created a function that takes in input a doc_id and displays all the pages of the document, with the newly refined labels (from ConvNext + BERT), and on top the old, metadata labels, for comparison. 

ConvNext seems to be doing a great job in finding useless pages, rarely however discarding intent pages. This could be resolved by penalising this kind of classification (penalising false positives instead of false negatives, i.e. better to miss a useless page rather than discarding an intent page). Right now ConvNext never misses a useless pages, but sometimes it labels at useless an intent page. Or at least that is what seems to me by visual inspection. 

Visual inspection also confirms that BERT can distinguish in which page(s) is present changeofaddress and which pages have instead text related to mandates intent. In this way the labels are much better than metadata ones, and this is also automated, with the needing of a very small amount of human labelling.


## Usage:
Metadata labels (noisy/inaccurate) cleaning to improve performance of the final classifier (Donut or LayoutLM)
