import optuna
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
from config import *

class ModelTrainer:
    def __init__(self):
        self.best_model = None
        self.best_params = None
        self.best_score = 0
        self.feature_columns = None
        
    def objective(self, trial):
        """Optuna objective function for hyperparameter optimization"""
        model_name = trial.suggest_categorical("model", ["RandomForest", "SVM", "XGBoost", "LogisticRegression"])
        
        if model_name == "RandomForest":
            n_estimators = trial.suggest_int("n_estimators", 50, 300)
            max_depth = trial.suggest_int("max_depth", 2, 20)
            min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
            min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 5)
            
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=RANDOM_STATE
            )
            
        elif model_name == "SVM":
            C = trial.suggest_float("C", 0.1, 10.0, log=True)
            kernel = trial.suggest_categorical("kernel", ["linear", "poly", "rbf"])
            gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
            
            clf = SVC(
                C=C,
                kernel=kernel,
                gamma=gamma,
                probability=True,
                random_state=RANDOM_STATE
            )
            
        elif model_name == "XGBoost":
            n_estimators = trial.suggest_int("n_estimators", 50, 300)
            max_depth = trial.suggest_int("max_depth", 2, 15)
            learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
            subsample = trial.suggest_float("subsample", 0.6, 1.0)
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.6, 1.0)
            
            clf = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                use_label_encoder=False,
                eval_metric='logloss',
                random_state=RANDOM_STATE
            )
            
        else:  # LogisticRegression
            C = trial.suggest_float("C", 0.1, 10.0, log=True)
            penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
            solver = "liblinear" if penalty == "l1" else "lbfgs"
            
            clf = LogisticRegression(
                C=C,
                penalty=penalty,
                solver=solver,
                random_state=RANDOM_STATE
            )
        
        # Perform cross-validation
        scores = cross_val_score(
            clf, 
            self.X_train, 
            self.y_train, 
            cv=CV_FOLDS, 
            scoring='accuracy'
        )
        
        return scores.mean()
    
    def optimize_hyperparameters(self, X_train, y_train):
        """Optimize hyperparameters using Optuna"""
        print("🔍 Starting hyperparameter optimization with Optuna...")
        
        self.X_train = X_train
        self.y_train = y_train
        
        study = optuna.create_study(direction='maximize')
        study.optimize(self.objective, n_trials=OPTUNA_TRIALS)
        
        self.best_params = study.best_trial.params
        self.best_score = study.best_trial.value
        
        print(f"✅ Best cross-validation score: {self.best_score:.4f}")
        print(f"✅ Best parameters: {self.best_params}")
        
        return study
    
    def train_best_model(self, X_train, y_train, X_test, y_test):
        """Train the best model with optimized hyperparameters"""
        print("🚀 Training best model with optimized hyperparameters...")
        
        best_model_name = self.best_params.pop("model")
        
        if best_model_name == "RandomForest":
            model = RandomForestClassifier(**self.best_params, random_state=RANDOM_STATE)
        elif best_model_name == "SVM":
            model = SVC(**self.best_params, random_state=RANDOM_STATE)
        elif best_model_name == "XGBoost":
            model = XGBClassifier(**self.best_params, random_state=RANDOM_STATE)
        else:  # LogisticRegression
            model = LogisticRegression(**self.best_params, random_state=RANDOM_STATE)
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Evaluate on test set
        y_pred = model.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Test accuracy: {test_accuracy:.4f}")
        
        # Store the best model
        self.best_model = model
        
        return model, test_accuracy
    
    def evaluate_model(self, model, X_test, y_test):
        """Comprehensive model evaluation"""
        print("📊 Evaluating model performance...")
        
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"📈 Model Performance:")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   Precision: {report['1']['precision']:.4f}")
        print(f"   Recall: {report['1']['recall']:.4f}")
        print(f"   F1-Score: {report['1']['f1-score']:.4f}")
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def get_feature_importance(self, model, feature_names):
        """Extract feature importance from the model"""
        print("🎯 Extracting feature importance...")
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importance = np.abs(model.coef_[0])
        else:
            print("⚠️ Model doesn't support feature importance extraction")
            return None
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        print("🏆 Top 10 Most Important Features:")
        for idx, row in importance_df.head(10).iterrows():
            print(f"   {row['feature']}: {row['importance']:.4f}")
        
        return importance_df
    
    def save_model(self, model, filepath='bird_prediction_model.pkl'):
        """Save the trained model"""
        print(f"💾 Saving model to {filepath}...")
        joblib.dump(model, filepath)
        print("✅ Model saved successfully!")
    
    def load_model(self, filepath='bird_prediction_model.pkl'):
        """Load a trained model"""
        print(f"📂 Loading model from {filepath}...")
        model = joblib.load(filepath)
        print("✅ Model loaded successfully!")
        return model
