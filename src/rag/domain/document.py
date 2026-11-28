from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path





#base class
class Document(ABC):
    """ Base document class whihc will be inhertited by all subclasses 
    """
    doc_counts=0
    def __init__(self,name,filesize,createdat,filepath):
        self.name=name
        self.filesize = filesize
        self.createdat = createdat        
        self.filepath = filepath

    @abstractmethod
    def extract(self):
        pass
    
    @abstractmethod
    def clean(self):
        pass



class PDFDocument(Document):
    """
    creating a pdfdocumnet class from base class document
    """
    def __init__(self,name,filesize,createdat,
                 filepath):
        super().__init__(name,filesize,createdat,
                 filepath)
        self.pagescount=None
        self.filetype="PDF"
    
    def extract(self):
        # PDF data extarction will be happen here 
        pass
    def clean(self):
        pass


class XlDocument(Document):
    """
        creating a xldocument class from base class document
    """
    def __init__(self,name,filesize,createdat,
                     filepath):
        super().__init__(name,filesize,createdat,
                     filepath)
        self.worksheetcount=None
        self.filetype="XL"
    def extract(self):
        # XL data extraction  will be happen here 
        pass
    def clean(self):
            pass

class WordDocument(Document):
    """
        creating a worddocument class from base class document
    """
    def __init__(self,name,filesize,createdat,
                         filepath):
        super().__init__(name,filesize,createdat,
                         filepath)
        self.pagescount=None
        self.filetype="WORD"
    def extract(self):
        "etract pages,count ,text etc"
        pass

    def clean(self):
        pass


class DocumentFactory():

    #static method
    @staticmethod
    def create_document(file_name,file_path,file_size,created_at):
         extension=Path(file_name).suffix
        

         if extension.lower() == '.pdf':
               return PDFDocument(name=file_name,filesize=file_size,createdat=created_at,filepath=file_path)
         elif extension.lower() in [".xls",".xlsx"]:
              return XlDocument(name=file_name,filesize=file_size,createdat=created_at,filepath=file_path)
         elif extension.lower() in [".doc",".docx"]:
              return WordDocument(name=file_name,filesize=file_size,createdat=created_at,filepath=file_path)
         
              

    
        
