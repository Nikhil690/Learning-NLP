import re

def extract_usernames(text):
    """
    Extracts the usernames from any email addresses present in a given text.
    The username is defined as the local part of the email address (before the '@').
    """
    # Regular expression pattern to match email addresses
    # The parentheses () around the first part create a capture group for the username
    email_pattern = r'\b([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'
    
    # re.findall returns a list of all matched capture groups (i.e., just the usernames)
    usernames = re.findall(email_pattern, text)
    
    return usernames

if __name__ == "__main__":
    sample_text = """
    Welcome to our platform! If you have any issues, please contact support@example.com.
    For billing inquiries, reach out to billing.department@company-corp.org.
    Our CEO, Jane Doe, can be reached at jane.doe+direct@startup.io.
    Make sure not to send emails to invalid formats like missing_domain@ or @missingusername.com.
    Also cc head_of_engineering123@tech.net on technical questions.
    """
    
    print("="*50)
    print("Original Text:\n", sample_text.strip())
    print("="*50, "\n")
    
    extracted = extract_usernames(sample_text)
    
    print("Extracted Usernames:")
    for idx, username in enumerate(extracted, start=1):
        print(f"{idx}. {username}")
