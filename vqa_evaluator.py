"""
VQA Evaluation Module - Refactored to work directly with datasets
Contains VQA evaluation tools without requiring JSON file I/O
"""
import re
import sys
from collections import defaultdict


class VQAEval:
    def __init__(self, n=2):
        self.n = n
        self.accuracy = {}
        self.evalQA = {}
        self.evalQuesType = {}
        self.evalAnsType = {}
        
        self.contractions = {
            "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
            "couldnt": "couldn't", "couldn'tve": "couldn't've", "couldnt've": "couldn't've",
            "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't",
            "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't", "havent": "haven't",
            "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's", "howd": "how'd",
            "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm",
            "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've",
            "itll": "it'll", "let's": "let's", "maam": "ma'am", "mightnt": "mightn't",
            "mightnt've": "mightn't've", "mightn'tve": "mightn't've", "mightve": "might've",
            "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't", "notve": "not've",
            "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at", "'ows'at": "'ow's'at",
            "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've",
            "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't",
            "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebodyd": "somebodyd",
            "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've",
            "somebodyll": "somebody'll", "somebodys": "somebody's", "someoned": "someone'd",
            "someoned've": "someone'd've", "someone'dve": "someone'd've", "someonell": "someone'll",
            "someones": "someone's", "somethingd": "something'd", "somethingd've": "something'd've",
            "something'dve": "something'd've", "somethingll": "something'll", "thats": "that's",
            "thered": "there'd", "thered've": "there'd've", "there'dve": "there'd've",
            "therere": "there're", "theres": "there's", "theyd": "they'd", "theyd've": "they'd've",
            "they'dve": "they'd've", "theyll": "they'll", "theyre": "they're", "theyve": "they've",
            "twas": "'twas", "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've",
            "weve": "we've", "werent": "weren't", "whatll": "what'll", "whatre": "what're",
            "whats": "what's", "whatve": "what've", "whens": "when's", "whered": "where'd",
            "wheres": "where's", "whereve": "where've", "whod": "who'd", "whod've": "who'd've",
            "who'dve": "who'd've", "wholl": "who'll", "whos": "who's", "whove": "who've",
            "whyll": "why'll", "whyre": "why're", "whys": "why's", "wont": "won't",
            "wouldve": "would've", "wouldnt": "wouldn't", "wouldnt've": "wouldn't've",
            "wouldn'tve": "wouldn't've", "yall": "y'all", "yall'll": "y'all'll",
            "y'allll": "y'all'll", "yall'd've": "y'all'd've", "y'alld've": "y'all'd've",
            "y'all'dve": "y'all'd've", "youd": "you'd", "youd've": "you'd've",
            "you'dve": "you'd've", "youll": "you'll", "youre": "you're", "youve": "you've"
        }
        self.manualMap = {
            'none': '0', 'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
            'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'
        }
        self.articles = ['a', 'an', 'the']
        
        self.periodStrip = re.compile(r"(?!<=\d)(\.)(?!\d)")
        self.commaStrip = re.compile(r"(\d)(\,)(\d)")
        self.punct = [';', r"/", '[', ']', '"', '{', '}', '(', ')', '=', '+', '\\', '_', '-',
                      '>', '<', '@', '`', ',', '?', '!']

    def evaluate(self, val_dataset, predictions_dict):
        """
        Evaluate predictions against ground truth from validation dataset
        
        Args:
            val_dataset: HuggingFace dataset with ground truth annotations
            predictions_dict: Dict mapping question_id -> predicted answer string
        
        Returns:
            Dictionary with evaluation results
        """
        # Build ground truth mapping from dataset
        gt_by_qid = {}
        for item in val_dataset:
            qid = item['question_id']
            gt_by_qid[qid] = {
                'answers': item['answers'],
                'question_type': item['question_type'],
                'answer_type': item['answer_type']
            }
        
        # Filter to only questions we have predictions for
        valid_qids = [qid for qid in predictions_dict.keys() if qid in gt_by_qid]
        
        if len(valid_qids) == 0:
            print("Warning: No matching question IDs found between predictions and ground truth")
            return {
                'overall': 0.0,
                'num_evaluated': 0,
                'perQuestionType': {},
                'perAnswerType': {},
                'evalQA': {}
            }
        
        accQA = []
        accQuesType = defaultdict(list)
        accAnsType = defaultdict(list)
        
        print(f"Computing accuracy for {len(valid_qids)} questions...")
        
        for step, qid in enumerate(valid_qids):
            gt_data = gt_by_qid[qid]
            pred_answer = predictions_dict[qid]
            
            # Preprocess ground truth answers
            gt_answers = []
            for ans_dict in gt_data['answers']:
                ans = ans_dict['answer'].replace('\n', ' ').replace('\t', ' ').strip()
                gt_answers.append(ans)
            
            # Preprocess predicted answer
            pred_answer = pred_answer.replace('\n', ' ').replace('\t', ' ').strip()
            
            # Apply text normalization if there are multiple different answers
            if len(set(gt_answers)) > 1:
                gt_answers_processed = []
                for ans in gt_answers:
                    ans = self.processPunctuation(ans)
                    ans = self.processDigitArticle(ans)
                    gt_answers_processed.append(ans)
                gt_answers = gt_answers_processed
                pred_answer = self.processPunctuation(pred_answer)
                pred_answer = self.processDigitArticle(pred_answer)
            
            # Calculate accuracy
            gtAcc = []
            for i, gtAns in enumerate(gt_answers):
                otherGTAns = [gt_answers[j] for j in range(len(gt_answers)) if j != i]
                matchingAns = [ans for ans in otherGTAns if ans == pred_answer]
                acc = min(1, float(len(matchingAns)) / 3)
                gtAcc.append(acc)
            
            avgGTAcc = float(sum(gtAcc)) / len(gtAcc)
            
            # Store results
            quesType = gt_data['question_type']
            ansType = gt_data['answer_type']
            
            accQA.append(avgGTAcc)
            accQuesType[quesType].append(avgGTAcc)
            accAnsType[ansType].append(avgGTAcc)
            
            self.evalQA[qid] = round(100 * avgGTAcc, self.n)
            
            if step % 100 == 0:
                self.updateProgress(step / float(len(valid_qids)))
        
        self.updateProgress(1.0)
        
        # Calculate final metrics
        self.accuracy['overall'] = round(100 * float(sum(accQA)) / len(accQA), self.n)
        self.accuracy['perQuestionType'] = {
            quesType: round(100 * float(sum(accQuesType[quesType])) / len(accQuesType[quesType]), self.n)
            for quesType in accQuesType
        }
        self.accuracy['perAnswerType'] = {
            ansType: round(100 * float(sum(accAnsType[ansType])) / len(accAnsType[ansType]), self.n)
            for ansType in accAnsType
        }
        
        print("\nDone computing accuracy")
        
        return {
            'overall': self.accuracy['overall'],
            'num_evaluated': len(valid_qids),
            'perQuestionType': self.accuracy['perQuestionType'],
            'perAnswerType': self.accuracy['perAnswerType'],
            'evalQA': self.evalQA
        }

    def processPunctuation(self, inText):
        outText = inText
        for p in self.punct:
            if (p + ' ' in inText or ' ' + p in inText) or (re.search(self.commaStrip, inText) is not None):
                outText = outText.replace(p, '')
            else:
                outText = outText.replace(p, ' ')
        outText = self.periodStrip.sub("", outText, re.UNICODE)
        return outText

    def processDigitArticle(self, inText):
        outText = []
        tempText = inText.lower().split()
        for word in tempText:
            word = self.manualMap.setdefault(word, word)
            if word not in self.articles:
                outText.append(word)
        for wordId, word in enumerate(outText):
            if word in self.contractions:
                outText[wordId] = self.contractions[word]
        outText = ' '.join(outText)
        return outText

    def updateProgress(self, progress):
        barLength = 20
        status = ""
        if isinstance(progress, int):
            progress = float(progress)
        if not isinstance(progress, float):
            progress = 0
            status = "error: progress var must be float\r\n"
        if progress < 0:
            progress = 0
            status = "Halt...\r\n"
        if progress >= 1:
            progress = 1
            status = "Done...\r\n"
        block = int(round(barLength * progress))
        text = "\rFinished Percent: [{0}] {1}% {2}".format(
            "#" * block + "-" * (barLength - block), 
            int(progress * 100), 
            status
        )
        sys.stdout.write(text)
        sys.stdout.flush()


def evaluate_vqa_predictions(predictions_dict, val_dataset):
    """
    Simple interface to evaluate VQA predictions directly from dataset
    
    Args:
        predictions_dict: Dict mapping question_id -> predicted answer string
        val_dataset: HuggingFace validation dataset with ground truth
    
    Returns:
        Dictionary with evaluation results including overall accuracy and breakdowns
    """
    # Create VQAEval object and evaluate
    vqaEval = VQAEval(n=2)
    eval_results = vqaEval.evaluate(val_dataset, predictions_dict)
    
    # Print results
    print("\n" + "="*50)
    print("VQA EVALUATION RESULTS")
    print("="*50)
    print(f"Number of evaluated questions: {eval_results['num_evaluated']}")
    print(f"Overall Accuracy: {eval_results['overall']:.2f}")
    
    print("\nPer Question Type Accuracy:")
    for quesType in sorted(eval_results['perQuestionType'].keys()):
        print(f"  {quesType}: {eval_results['perQuestionType'][quesType]:.2f}")
    
    print("\nPer Answer Type Accuracy:")
    for ansType in sorted(eval_results['perAnswerType'].keys()):
        print(f"  {ansType}: {eval_results['perAnswerType'][ansType]:.2f}")
    
    return eval_results