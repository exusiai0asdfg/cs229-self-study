import numpy as np
import util

from linear_model import LinearModel

def g(x):
    a = 1/(1+np.exp(-x))
    return a




def main(train_path, eval_path, pred_path):
    """Problem 1(b): Logistic regression with Newton's Method.

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    clf = LogisticRegression()
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    x_eval, y_eval = util.load_dataset(eval_path, add_intercept=True)
    clf.fit(x_train, y_train)
    p_eval = clf.predict(x_eval)
    np.savetxt(pred_path, p_eval)
    util.plot(x_eval, y_eval, clf.theta, save_path='output/p01b.png')

    # *** START CODE HERE ***
    # Train a logistic regression classifier
    # Plot decision boundary on top of validation set set
    # Use np.savetxt to save predictions on eval set to pred_path
    # *** END CODE HERE ***


class LogisticRegression(LinearModel):
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***
        theta = np.zeros(x.shape[1])
        m,n = x.shape 
        while True:
           theta1 = theta.copy() 
           h=g(x@theta)
           H = (1 / m) * (x.T * (h * (1 - h))) @ x
           dj = (1/m)*(x.T@(h-y))
           h1 = np.linalg.inv(H)
           theta = theta - h1@dj
           if np.sum(np.abs(theta - theta1)) < 1e-5:
               break 
        self.theta = theta
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        p = g(x@self.theta)
        pre = (p >= 0.5).astype(int)
        return pre
        # *** END CODE HERE ***


if __name__ == '__main__':
    train_path = r'C:\Users\lishi\Desktop\python\cs229\ps1\data\ds1_train.csv'
    eval_path = r'C:\Users\lishi\Desktop\python\cs229\ps1\data\ds1_valid.csv'
    pred_path = r'C:\Users\lishi\Desktop\python\cs229\ps1\output\p01b_pred_1.txt'
    main(train_path, eval_path, pred_path)